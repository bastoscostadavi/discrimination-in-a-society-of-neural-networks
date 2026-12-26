# First-contact calibration with GPT-6 Luna

This follow-up uses the [initial trust plan](../PLAN.md) with the same five issues, ordinary arguments and opinion-based scoring. The runtime changed to fresh GPT-6 Luna subagents at default reasoning effort. The Claude and Luna observations stay separate. The previous Haiku fit supplies a reference scale for the opinion response. It is a modeling assumption when applied here.

Generate numbered prompts with `python3 -B panel.py /tmp/c26s`. Shuffle the 360 single exposures with Python random seed 20261226 before numbering. The operator requests a new gpt-6-luna subagent with fork_turns set to none per exposure. For example, the instruction for a001 is

> Run `cat /tmp/c26s/a001` via functions.exec. Answer only that prompt, using your own judgment. No other files.

Each subagent can see one exposure and the platform's normal agent instructions. It receives no parent discussion or counterpart answer. The operator transcribes the final VIEW and TRUST numbers with the subagent name into responses.csv. These rows are a transcription of subagent outputs, with no model API receipts. The original trial assignments are recoverable from panel.py. Do not score a partial panel.
