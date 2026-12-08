"""One task vocabulary and one interpretation of half-open subtask intervals for both writers."""
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


class Vocabulary:
    def __init__(self):
        self.words = []
        self.ids = {}

    def id(self, text):
        if not isinstance(text, str):
            raise ValueError("task and subtask text must be strings")
        if text not in self.ids:
            self.ids[text] = len(self.words)
            self.words.append(text)
        return self.ids[text]

    def write(self, path, label):
        # A reader using iloc[-1] for an unlabelled frame must obtain empty text.
        words = [*self.words, ""] if label == "subtask" else self.words
        frame = pd.DataFrame({label+"_index": np.arange(len(words), dtype=np.int64)},
                             index=pd.Index(words, name=label, dtype="str"))
        pq.write_table(pa.Table.from_pandas(frame, preserve_index=True), path, compression="zstd")


def encode_segments(length, segments, vocab):
    labels = np.full(length, -1, dtype=np.int64)
    end = 0
    normalized = []
    for segment in segments:
        lo, hi = segment["start_frame"], segment["end_frame"]
        text = segment["action_text"]
        if type(lo) is not int or type(hi) is not int or not end <= lo < hi <= length:
            raise ValueError(f"invalid or overlapping subtask interval [{lo}, {hi}) for {length} frames")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("subtask text must contain a label")
        labels[lo:hi] = vocab.id(text)
        normalized.append({"skill": None, **segment})
        end = hi
    return labels, normalized
