# Step 3: Control the output with instructions

**Goal:** Get the output you need: omit punctuation, spell proper names correctly, or correct a draft from another speech recognizer.

## Why a speech recognizer can follow instructions

The second half of BlackBear-ASR is a language model. The acoustic encoder converts audio into a sequence of vectors, which the language model receives along with your text instruction. You can tell it how to write the output in plain text without switching models.

## 1. Omit punctuation or output JSON

```python
asr.transcribe("a.wav", punctuation=False)     # 今天天氣很好我們去公園
asr.transcribe("a.wav", json_output=True)      # {"transcript": "今天天氣很好，我們去公園。"}
```

These options help with subtitle alignment, indexing transcripts for search, or passing the result to another program.

## 2. Hotwords: provide names and terms ahead of time

```python
asr.transcribe("news.wav", hotwords=["台積電", "黃仁勳", "輝達"])
```

On an in-house Mandarin test set, providing a hotword list raised rare-term accuracy from 87.2% to 98.3% (239 recordings, 461 rare terms). When the model received only distractors (terms not spoken in the recording) on the same test set, it wrote about 0.3% of those terms into the output. Conditions in actual use may differ; see the caution below.

Recommendations:

- Provide 1 to 7 terms at a time. Hotwords are most effective for people's names, place names, and product names. The model was trained with lists of this length, and lists longer than 7 terms trigger a warning.
- Use the spelling you want in the output, such as “臺北” or “台北”. Include both forms if a term may appear in Chinese or English, such as “外翻” and `valgus`.
- **Keep numbers off the list**, including angles, ages, amounts, and dates. The program warns if the list contains numbers; the test below shows why.

**Caution: Reusing one list for a whole recording can introduce terms that no one said, even with only 1 to 10 terms.** This is especially likely when a hotword sounds like something common. For example, if “QoQ” is in the list, the model might write “QoQ” when the speaker says “Q&A”. In an investor briefing with 62 segments, one user's one-term list caused an unspoken term to appear in one segment; a 10-term list caused it to happen in nine segments ([issue #11](https://github.com/OpenFormosa/blackbear-asr/issues/11)).

To reduce these errors:

- Include only terms likely to appear in the current segment. For a long recording, change the list by segment or agenda item instead of using one list throughout.
- Remove abbreviations that sound like common expressions unless they're likely to be spoken.
- For important recordings, compare the results with and without hotwords.
- For long recordings, use a separate list per segment: `asr.segments("lecture.wav", hotwords={0: [...], 1: [...]})`. Each key is a segment index. See the section on long recordings in Step 2.

### Test results: Hotwords help with spelling, not with unclear speech

One user ran eight tests on a 26-minute classroom recording with mixed Chinese and English medical terminology. The phone was recording from a seat in the classroom.

- Providing topic-specific hotwords for each segment raised term accuracy from 12.5% to about 55% and reduced unrelated English hallucinations.
- The overall difference from the final corrected transcript (about 50%) barely changed. Hotwords are appended to the text instruction; the acoustic encoder doesn't receive them.
- The user added “25 degrees” to the list based on the textbook. Both runs with hotwords reported 25. All four runs without hotwords reported 20, which is what the teacher actually said.

**When the versions with and without hotwords disagree, prefer the one without them.** To verify numbers in the transcript, cut 2- to 4-second clips and transcribe them again without hotwords.

## 3. Correct a draft from another recognizer

If you already have output from another system, give BlackBear-ASR the draft so it can correct it against the audio:

```python
draft = "今天的會議我們討論第三級的預算"
asr.transcribe("meeting.wav", draft=draft)
```

On an in-house Mandarin test set of 250 clips, the error rate of a Whisper large-v3 draft dropped from 7.47% to 4.33% after correction. That's also lower than the 5.32% error rate of direct BlackBear-ASR transcription. The systems make different mistakes, so the draft provides another perspective.

Correction typically changes only a small share of characters (about 15% in the classroom recording above). **The changes can be useful, but unchanged words are not proof that those words were spoken.** Use a draft from another recognizer when possible. If you supply BlackBear-ASR's own output, with or without hotwords, its errors may carry over unchanged. A draft must correspond to a single clip of no more than 30 seconds.

## 4. Ask questions about the audio

```python
asr.ask("class.wav", "這段音訊有沒有提到「老師」？")              # 有／沒有
asr.ask("a.wav", "這段音訊是什麼語言？")                          # 臺灣華語／臺語／…
asr.ask("a.wav", "說話者的音高大約多少？")                        # 音高偏低，基頻約 135 Hz。
asr.ask("a.wav", "這段音訊有幾位說話者？有沒有人同時說話？")      # 兩位說話者，有重疊說話。
```

These examples ask whether the audio mentions “teacher”, what language is spoken, the speaker's approximate pitch, and how many speakers there are and whether their speech overlaps.

Keyword questions reached 99.2% accuracy on the in-house Mandarin test set, but most of its "no" questions used words far from the topic. Retested on Common Voice: when the word was spoken, the answer was right 99.6% of the time; when it was not, words far from the topic (such as 颱風 or 便當) were almost always answered correctly, but common two-character words from similar sentences only about 44% of the time, and similar-sounding words about 41%. **A "yes" does not mean the word is in the recording**; a "no" is more reliable. The correlation between the model's pitch estimates and the measured fundamental frequency was 0.971.

On the classroom recording made from a distance, the model answered only 28 of 32 questions correctly. A “no” to a question about a Chinese term can be useful, but **it answered “yes” to every question about a number**, including the mutually contradictory values of 25, 20, and 15 degrees. It also often missed English proper names.

Open-ended requests such as “describe the emotion” or “describe the recording environment” haven't been validated. Treat those answers as suggestions, not as reliable results.

## 5. Transcribe overlapping speech

```python
asr.transcribe("overlap.wav",
               instruction="這段音訊有多位說話者，請依照開始說話的順序，分別寫出每個人說的話。")
# 說話者一：……
# 說話者二：……
```

This instruction asks for each person's words separately, in the order the speakers start speaking. The feature is still unreliable. Across 150 recordings mixing two speakers, the error rate was about 7% for the main speaker but about 27% across both lines combined.

Don't use this for distant classroom recordings. When asked how many speakers there were, the model reported a single speaker in all six tested clips. With the instruction above, it made up a line of speech for the second speaker.

## 6. Write your own instructions

You can pass any text to `instruction=`, but the model is reliable only on types of instructions it was trained on. The examples above are the most reliable ways to phrase the instructions. See the model card's supported instructions for the full list.

Next: [Step 4: Live captions](04-streaming.en.md)
