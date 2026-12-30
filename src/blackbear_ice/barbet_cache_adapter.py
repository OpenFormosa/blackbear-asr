"""Storage-aware snapshots; never roll back only attention KV."""
import copy
import torch

class BarbetCacheAdapter:
    @staticmethod
    def clone(cache):
        if cache is None: return None
        result=copy.copy(cache)
        for name,value in vars(cache).items():
            if isinstance(value,list):
                setattr(result,name,[v.detach().clone() if isinstance(v,torch.Tensor) else copy.deepcopy(v) for v in value])
            elif isinstance(value,torch.Tensor): setattr(result,name,value.detach().clone())
            else: setattr(result,name,copy.deepcopy(value))
        # Restore the views into cloned backing buffers, including spare capacity.
        for name in ('key','value'):
            tensors=getattr(result,f'{name}_cache')
            backing=getattr(result,f'_{name}_cache_storage')
            for i,storage in enumerate(backing):
                if storage is not None and tensors[i] is not None:
                    tensors[i]=storage[:,:,:tensors[i].shape[2]]
        return result
    @staticmethod
    def reserve(cache,room):
        """Room for `room` more positions in the attention buffers.  They grow by doubling, so appending stays cheap on average."""
        for name in ('key','value'):
            tensors=getattr(cache,f'{name}_cache'); backing=getattr(cache,f'_{name}_cache_storage')
            for i,storage in enumerate(backing):
                if storage is None or tensors[i] is None: continue
                used=tensors[i].shape[2]
                if storage.shape[2]>=used+room: continue
                grown=storage.new_empty(*storage.shape[:2],1<<(used+room-1).bit_length(),storage.shape[3])
                grown[:,:,:used].copy_(tensors[i]); backing[i]=grown; tensors[i]=grown[:,:,:used]
    @staticmethod
    def branch(cache):
        """A throwaway continuation whose cost does not depend on the length (clone() also copies the attention buffers).
        Convolution and SSM states have a fixed size and are copied.  The attention buffers are shared: the branch writes only behind
        the positions of `cache`, and `cache` overwrites them when it advances.  So use one branch at a time, and drop it before
        `cache` advances."""
        result=copy.copy(cache)
        for name,value in vars(cache).items():
            if isinstance(value,list):
                fixed=name in ('conv_cache','ssm_cache')
                setattr(result,name,[v.clone() if fixed and v is not None else v for v in value])
        return result
    @staticmethod
    def reorder(cache,indices):
        result=BarbetCacheAdapter.clone(cache); result.reorder_cache(indices); return result
    @staticmethod
    def nbytes(cache):
        if cache is None:return 0
        pointers={}
        for v in vars(cache).values():
            for t in (v if isinstance(v,list) else [v]):
                if isinstance(t,torch.Tensor): pointers[t.untyped_storage().data_ptr()]=t.untyped_storage().nbytes()
        return sum(pointers.values())
    @staticmethod
    def replay(model,embeddings):
        with torch.no_grad():return model.model(inputs_embeds=embeddings,use_cache=True,return_dict=True).past_key_values
