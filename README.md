# How CFG Shapes Sample Diversity

[Live visualization](https://bangshingeun.github.io/2026_diffusion_project/how-cfg-shapes-sample-diversity/) · [Source code](https://github.com/BANGSHINGEUN/2026_diffusion_project)

This project explores how classifier-free guidance (CFG) steers diffusion samples and why making them match a condition more closely can reduce their diversity. The interactive 2D simulator models two fractal trees as a Gaussian mixture and shows how the score fields guide particles as noise falls. You can vary the condition and guidance strength while keeping the starting particles fixed, then compare how many reach the requested branches and how widely their endpoints spread. [Introduction](https://bangshingeun.github.io/2026_diffusion_project/how-cfg-shapes-sample-diversity/#introduction)

## Try the simulation

Open the [simulator](https://bangshingeun.github.io/2026_diffusion_project/how-cfg-shapes-sample-diversity/#sampling). Every run starts with the same 1,200 dots.

1. Start with **Tree A**. Turn on all three **Score fields**, then select **Reset → Play time**. The red arrows use both trees, the blue arrows use the selected condition and the green arrows show the guided score. Click a point to compare all three at the same location.
2. Choose **Subtree** and **Target noise 0.01**. Select **Final → w = 0 → Play w**. Time stays fixed. Watch which branches gain dots and which empty out as guidance increases. Set the slider to 1 and 8 to reproduce the comparison below.
3. Switch to **Both trees** and repeat. Every sample already satisfies this condition, so the arrows coincide and the final dots stay in place as the strength changes.

Turn on **Tilted density** above the plot to compare the dots with $\tilde p_t(x)\propto p_t(x)\,p_t(C\mid x)^w$. From light to dark, the purple regions enclose approximately 95%, 80% and 50% of its mass. The readout gives the fraction and count of particles inside each contour, including particles beyond the current view. The guided score equals the score of the tilt at each time. Following it reproduces the tilted family when that family satisfies the forward Fokker–Planck equation and the starting law matches. Here every run uses shared standard Gaussian starts.

## Mathematical background

A score points toward increasing log density at a fixed noise level. For the event $C$ that a sample came from the orange subtree, the unconditional score is $s_u=\nabla_x\log p_t(x)$ and the conditional score is $s_c=\nabla_x\log p_t(x\mid C)$. Bayes’ rule gives $p_t(x\mid C)/p_t(x)=\Pr(C\mid X_t=x)/\Pr(C)$. The prior is constant in $x$, so the difference between the scores is the gradient of the log posterior.

$$
s_{\mathrm{CFG}}=s_c+(w-1)(s_c-s_u)
=\nabla_x\log p_t(x\mid C)+(w-1)\nabla_x\log\Pr(C\mid X_t=x).
$$

At $w=0$ the sampler follows the unconditional score. At $w=1$ it follows the conditional score. Above 1, guidance adds a push toward positions that give clearer evidence of a subtree origin. The sampler integrates $dx/dt=-s_{\mathrm{CFG}}/2$ as variance-time $t$ decreases to zero. [Interpretation](https://bangshingeun.github.io/2026_diffusion_project/how-cfg-shapes-sample-diversity/#conclusion)

## What the samples show

At step 64 of 128 with target noise 0.01, the shared fork has the **higher conditional density** (3.89 versus 2.69 per square unit). Yet gray branches also meet there. An observed dot is **more likely to have come from the subtree at the next fork** (97.6% versus 74.4% at the shared fork). These values explain the two terms in the score at this noise level. [See the two forks](https://bangshingeun.github.io/2026_diffusion_project/how-cfg-shapes-sample-diversity/#fork-comparison)

The final figure follows the same starting dots to $t=0$ at three strengths, holding the subtree and target noise fixed. [Compare the endpoints](https://bangshingeun.github.io/2026_diffusion_project/how-cfg-shapes-sample-diversity/#subtree-endpoints)

| Subtree at the final step | $w=0$ | $w=1$ | $w=8$ |
| --- | ---: | ---: | ---: |
| Samples assigned to the subtree, out of 1,200 | 387 | 1,154 | 1,200 |
| Fidelity (on-target fraction) | 32.3% | 96.2% | 100% |
| Diversity (effective area in square plot units) | 1.415 | 0.306 | 0.226 |

**Fidelity** counts a hit when the most probable branch group at the endpoint belongs to the subtree. **Diversity** uses every endpoint. A Gaussian kernel density estimate with bandwidth 0.04 gives the cloud’s effective area, the area of a uniform distribution with the same entropy.

Raising $w$ from 1 to 8 puts 46 more samples on target while shrinking their effective area by 26%. The shared trunk still qualifies, yet its count falls from 658 to zero. Stronger guidance can make individual samples clearer matches for the condition while making the collection less diverse.

### Does the final sample cloud cover more area than the tilt?

At target noise 0.01, Tree A and Tree B have only 1.1% density overlap. Centerlines and Edges have 72.7% overlap. At the same final step and guidance strength (<i>w</i> = 16), the CFG endpoints have **less** effective area than the tilt for Tree A (0.39 versus 0.88 square plot units) and **more** for Centerlines (1.32 versus 0.26). Raising guidance barely changes Tree A’s tilted area. For Centerlines, the tilted area falls from 1.70 at <i>w</i> = 1 to 0.26 at 16 while the dots still occupy the outer branches. All effective areas use the same Gaussian bandwidth of 0.04. [Endpoint maps and strength curves](figures/cfg-vs-tilt-diversity.svg) · [Numerical calculation](python/tilt_diversity_figure.py)

## Implementation

- **Model.** Two fractal trees contain 2,032 Gaussian components. Their known means, covariances and weights give the unconditional and branch-subset scores directly. Centerlines use numerical quadrature for the inner half of each branch’s transverse probability mass. Edges use its complement. Target noise adds the chosen residual variance to each component. [Model geometry](python/dataset.py) · [Condition scores](python/spatial_conditions.py)
- **Sampling.** Python and a C++ kernel integrate the trajectories from shared standard Gaussian draws in 128 steps, using Heun updates and an Euler update at the final step. The browser loads compressed trajectories on demand and interpolates between saved times and solved guidance strengths for playback. [Solver](python/engine.py) · [Playback](js/sweep.js)
- **Visualization.** JavaScript, Canvas and D3 draw the particles, score arrows and density contours. The fork diagram queries the tree model at two positions. The endpoint panels use the same saved trajectories as the simulator. [Interactive controls](js/app.js) · [Fork diagram](scripts/fork-comparison.mjs) · [Endpoint figures and metrics](scripts/subtree-endpoints.mjs)

## Reproduce the data and checks

To run the shipped site locally, launch `python3 -m http.server 3000` from the repository root and open [localhost:3000](http://localhost:3000/). All runtime data, fonts and libraries are included. For regeneration commands, numerical validation and the desktop/mobile browser test, see the [technical notes](docs/technical-notes.md#reproduce-the-data-and-checks).

## References

- Ho and Salimans (2022). *Classifier-Free Diffusion Guidance*. Figure 1 supplies the opening malamute comparison. [Paper](https://arxiv.org/abs/2207.12598)
- Karras et al. (2024). *Guiding a Diffusion Model with a Bad Version of Itself*. The two-class tree distribution and sampling schedule follow the authors’ toy example. [Paper](https://arxiv.org/abs/2406.02507) · [Code and attribution](NOTICE.md)
