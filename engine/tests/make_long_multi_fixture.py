#!/usr/bin/env python3
import sys

W = "\uFF5C"
BOS = "<" + W + "begin\u2581of\u2581sentence" + W + ">"
USER = "<" + W + "User" + W + ">"
ASST = "<" + W + "Assistant" + W + ">"

path = sys.argv[1] if len(sys.argv) > 1 else "tests/tmp_long_multi.txt"
story = open("tests/long_context_story_prompt.txt").read()
paras = [p for p in story.split("\n\n") if p.strip()]
user1 = "\n\n".join(paras)
user2 = ("Restate the first deployment port, the migration identifier, and "
         "the rollback owner exactly as given earlier.")
p = (BOS + "You are a careful assistant that answers from the document."
     + USER + user1
     + ASST + "Understood. I have read and memorized the document."
     + USER + user2
     + ASST)
open(path, "w", encoding="utf-8").write(p)
print("bytes", len(p.encode("utf-8")))
