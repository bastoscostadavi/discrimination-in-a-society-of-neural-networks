# Paired cross-topic speaker test

**Collection is incomplete.** The December 21 pilot supplies 193 verified first encounters and zero paired continuations. The current run did not obtain any fresh responses. The remaining 47 first encounters and 480 continuations require the same authenticated Claude Code environment and Haiku 5.5. The original paused archive is unchanged. No effect of returning speakers can be estimated from the partial panel.

[PLAN.md](PLAN.md) defines the contrasts. [predictions.csv](predictions.csv) gives model predictions in support points. At 35 initial support on both issues, returning minus new equals +3.20 under the shared shift, −0.07 under zero shift and 0 under frozen trust. The trust gain reached its upper fitting bound. These are predictions conditional on the fit.

[pilot.csv](pilot.csv) is an anonymized extract of 193 first responses, with original receipt and prompt digests. [pilot_summary.csv](pilot_summary.csv) summarizes just these responses. Of the 128 first messages meeting opposition in this subset, all moved the listener toward the message. No comparison with the same listener hearing from a different speaker is available.

From this folder, Python 3.10+ is sufficient for offline reproduction.

~~~sh
python3 -B verify.py
python3 -B study.py check
~~~

For the source-receipt and prompt provenance audit in the original working archive, run `python3 -B verify.py --archive`. This checks the model, usage, exact wrapper, full prompt, checksum, parsed response and case identifier against the source, then compares all three prompt generators on the 240 cases. Only numeric responses and digests are redistributed.

The following command submits missing calls through Claude Code. It first validates one reply before issuing further calls. Each call uses an isolated temporary directory and disallows tools. The expected model ID is `claude-haiku-5-5`. The runner stops if the alias resolves to a different model. Place a file named `.pause` in this folder to interrupt collection before a subsequent batch.

~~~sh
python3 -B study.py run --workers 4
python3 -B study.py check
~~~

A retry reuses valid receipts in the ignored live directory. After all 720 responses pass verification, the script writes paired.csv and contrasts.csv. The first branch keeps the original speaker, and the second changes its identity. The second prompt retains the entire first-exchange state, including the trust reminder. The test measures the combined effect of this source attribution and the memory provided. It does not identify the contribution of the numerical reminder separately. The pilot and new session could differ even with an identical model ID, so the report includes splits by initial collection source.
