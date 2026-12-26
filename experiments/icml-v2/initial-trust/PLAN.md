# Can first-contact prompts reproduce symmetric trust?

This plan predates collection of the new Haiku responses. We chose it after inspecting earlier studies in this repository. It is a calibration and validation protocol, with no claim of independent preregistration.

## Target

The paper initializes each directed link independently with raw distrust μ uniform on [−1,1] and uncertainty V=1. Thus the field k=μ/√2 has mean zero. Reliability Φ(−k) ranges from 24% to 76% and signed trust 2Φ(−k)−1 averages zero. The proposed six-level approximation uses μ equal to the six equal-probability bin midpoints, ±1/6, ±3/6 and ±5/6. The target mean is zero in expectation. Forcing the realized matrix to have exact mean zero would introduce dependence. The control in which every μ is zero suppresses the first opinion update on every link. The symmetric distribution allows both attraction and repulsion from the first encounter.

## Intervention and measurement

Give a listener a private historical record for a particular stranger, with the numbers of correct and incorrect choices on 100 unrelated two-option questions. Do not state how the listener should react. All records are fictional cues in a role-play. They carry no information about the side the speaker will actually advocate. Supply the cue only on the first meeting of each directed pair. On later meetings use the ordinary message history and the listener's last trust rating.

Keep the original five proposals, 40-agent framing and two fixed arguments per proposal. Independently reset the listener before each branch. Pair arguments in favor and against at identical starting views, speaker, issue and cue. For each pair measure D=(post-view in favor − post-view against)/2 in rating points. A negative D indicates net repulsion. Pairing removes any common drift independent of message side. Argument content can still matter. The TRUST response occurs after exposure and is excluded from the estimate of initial trust.

Calibration crosses all five issues, priors 20, 50 and 80, both message sides and 12 conditions (no cue plus records 5,15,25,35,45,50,55,65,75,85,95). This costs 360 calls. Only a complete panel enters selection. Fit one raw μ per cue to the paired opinion contrasts under the paper's scalar observation equation. Fix the opinion gain and shift at their archived 36-probe estimates. Fit within [−4,4]. Report sensitivity to setting the shift to zero and using the refitted gain. Both the scale of μ and the predicted effect sizes depend on this model. The observed sign of D is the direct manipulation check.

Select six distinct ordered cue levels minimizing total squared distance in fitted μ to the six targets, subject to strictly decreasing fitted distrust, three strictly repulsive and three strictly attractive mean effects with matching fitted signs. Do not reuse the no-cue or 50/100 controls in the six levels. If the sign pattern is unavailable, stop. The target is unreachable under this prompt grid.

## Held-out check and use

Hold out starting views 35 and 65 and new speaker/listener identities. Evaluate only the selected six records and both controls on all five topics, paired as before (160 calls). Refit μ for measurement only. Keep the original assignment. Require the correct direction for each level, absolute mean raw μ at most 1/12 and root mean squared deviation from the six target levels at most 1/6. These are design tolerances of one quarter and one half of the bin spacing. Report sensitivity and all topic contrasts. Five topics are too few to establish generalization beyond this agenda.

Generate the assignment for the five original population layouts only if validation passes. Map the original uniform draws to the corresponding six bins independently for each ordered pair, preserving schedules. Keep the same speakers and initial views across arms. The two controls are no cue and a common 50/100 cue, whose neutrality remains an empirical question. The runner collects only calibration and validation responses. No population responses are collected here.

A separate vote-only check substitutes a bare endorsement or rejection for each argument. It uses its own calibration, validation and output directory. This changes the observation protocol and must be reported separately. No pooling or replacement of a failed argument experiment.

## Population forecasts

Compare continuous uniform, six midpoint levels, homogeneous zero, and the six levels with raw μ shifted by ±0.15. The forecasts use the matched vector simulator, 40 directed draws per layout except for homogeneous zero, and 5 layouts. Inspect mean majority and 90% consensus on every issue at rounds 39, 78 and 195. Compare the original shift, zero shift and frozen trust. These simulations test discretization and sensitivity to the center of the distribution. They do not show which initial trust a prompt induces.
