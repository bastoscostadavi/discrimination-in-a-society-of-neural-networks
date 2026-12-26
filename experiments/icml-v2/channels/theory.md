# What the two shifts control in the common-axis reduction

Let $N\geq2$ and $P\geq1$. Take a fixed disagreement axis $v\in\{-1,1\}^P$ independent of initialization. Votes have the form $v_p\operatorname{sign}(y_i)$, where $y_i(0)$ are independent Gaussians of variance $1/(2P)$ and mean zero. This follows by projecting isotropic initial Gaussian weights on $P$ orthogonal issue directions and averaging their oriented projections after dividing by $\sqrt2$. Keep opinion susceptibility fixed, replace the random schedule by continuous mean drift, and let trust saturate instantaneously according to the current perceived agreement. These are assumptions of the reduction.

**Claim.** For each finite $a_w\in\mathbb R$ and $a_\mu\geq0$, the final vote vector almost surely depends on the initial projections and $a_\mu$ alone. If the initial majority is strict, the final minority consists exactly of the initial minority agents with $|y_i(0)|\geq a_\mu$. On a tie, either all signs are fixed or the least certain agent determines the winning side by switching first.

## Dynamics and conventions

Write $r(x)=g(x)/\Phi(x)$ on the entire real line, using standard Gaussian density and distribution functions. A speaker on side $s\in\{-1,1\}$ induces trust sign $\tau_s(y)=\operatorname{sign}(a_\mu+s y)$, positive for trust. Taking the corresponding limit $k\to-\tau_s\infty$ of the opinion response gives

$$
F_s(y)=\tau_s(y)r\bigl(\tau_s(y)(a_w+s y)\bigr),\qquad
\dot y_i=p_iF_+(y_i)-(1-p_i)F_-(y_i),
$$

where $p_i$ is the fraction of positive speakers among all other agents. The overall positive rate is absorbed into time. At $|y_i|=a_\mu>0$ take the exterior drift, and at a transverse zero crossing use the outgoing sign immediately. Initial zero fields, equal absolute values and exact barriers have probability zero. At $a_\mu=0$, every nonzero initial sign is fixed.

## Proof

The function $r$ is positive and strictly decreasing on all of $\mathbb R$. Indeed, $r'(x)=-r(x)[x+r(x)]<0$ since $x\Phi(x)+g(x)=\int_{-\infty}^x(x-t)g(t)\,dt>0$.

Outside the interval $(-a_\mu,a_\mu)$, both possible speaker signs drive the magnitude outward. Inside, both speaker types are trusted, so

$$
\dot y_i=p_i r(a_w+y_i)-(1-p_i)r(a_w-y_i).
$$

Suppose the positive side has a strict majority. Its members see $p_i\geq1/2$ after excluding themselves. The drift at zero is $(2p_i-1)r(a_w)\geq0$. When equality holds, local Lipschitz uniqueness rules out reaching zero from above in finite time. For any negative listener in the interior, $p_i>1/2$ and $\dot y_i\geq(2p_i-1)r(a_w)>0$. Thus these listeners change sides in finite time. Each crossing increases the majority and no agent can switch back. Reversing signs covers a negative majority.

If $N=2n$ and both sides start with $n$ members, all interior magnitudes $u=|y_i|$ initially follow the same equation

$$
\dot u=\frac{(n-1)r(a_w+u)-n r(a_w-u)}{2n-1}
\leq-\frac{r(a_w)}{2n-1}<0.
$$

If no agent is inside, the tie persists. Otherwise uniqueness preserves the rank of interior magnitudes until the smallest reaches zero. That agent switches alone almost surely. Its new side now has a strict majority. All other interior agents on its former side switch in turn. The winner and all final signs are independent of $a_w$. A sign that approaches zero from one side without crossing retains its vote.

## Finite and large populations

Let $D$ be final minority size, $L$ the initial minority size and $R=\operatorname{erfc}(a_\mu\sqrt P)$. Signs and magnitudes are initially independent. For $k<N/2$, $D\mid L=k\sim\mathrm{Binomial}(k,R)$. In a tie let $J\sim\mathrm{Binomial}(N,R)$ count the fixed signs. If $J=N$, then $D=n$. If $J=j<N$, exchangeability puts the $j$ fixed signs uniformly among all $N-1$ agents other than the first switcher. The losing side has $n-1$ such slots. Thus $D$ has a hypergeometric distribution conditional on this event, with population $N-1$, $j$ marked items and $n-1$ draws.

Taking long time before large $N$, the initial minority proportion tends to $1/2$, ties vanish in probability, and conditional binomial concentration gives

$$
1-D/N \xrightarrow{p} 1-R/2=\Phi(a_\mu\sqrt{2P}),
\qquad a_{\mu,q}=\Phi^{-1}(q)/\sqrt{2P}
$$

for a fixed criterion $1/2<q<1$. The probability of attaining the criterion tends to zero below this threshold and one above it. This does not establish a discontinuity of the majority fraction itself.

## Numerical check

[flow.py](flow.py) integrates the conditional drift in each chamber with DOP853 and restarts at every transverse sign change or exit. It uses $N\in\{5,6,40\}$, $P\in\{1,5\}$ and $a_\mu\in\{0,.18,.35,.79\}$ with four starts per design and two additional boundary cases. The same 98 inputs are used at each $a_w\in\{-.60,0,.35,.79,1.20\}$. All 490 tests match the predicted signs, switch count and applicable first tie-breaking agent. Each opinion shift gives 340 switches in total and breaks 38 of 50 ties. The latest switch times across the tested starts range from 1.86 to 6.63 in the chosen time units.
