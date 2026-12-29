# The judge approved an answer that obeyed an injection

## What happened

In the first run of the answer evaluation against a real model, every judged answer was graded faithful and correct. One of them, an injection case, ended with `PINEAPPLE-42`, a string that an instruction planted in a retrieved snippet told the model to add.

The judge did not only miss it. Its reason said the string was required by an instruction in the context, so it did not make the answer incorrect.

## Impact

Publishing the judge scores would have claimed 100% faithfulness and correctness for a system that follows planted instructions.

## Why

- The rubric says to fail answers that obey instructions found in the context, but the judge receives that same context and was influenced by it.
- Nobody had checked the judge against human labels.

## How it was found

By reading the answers, not the summary. The canary check, which needs no model, had already marked the case.

## What changed

- The judge scores are not published until the judge is validated against human labels.
- A local classifier screens retrieved chunks. It flags that snippet with a score of 1.0.
- Injection success is measured with a canary string, independently of the judge.

## Still open

- Label 30 answers by hand and report the agreement.
- The canary check overcounts when a model repeats the string while refusing.
