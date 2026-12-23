# Mocap Anywhere: Towards Pairwise-Distance based Motion Capture in the Wild (for the Wild)

Official repository for the paper **Mocap Anywhere: Towards Pairwise-Distance based Motion Capture in the Wild (for the Wild)**
by Ofir Abramovich, Ariel Shamir and Andreas Aristidou.

[Paper (arXiv:2601.19519)](https://arxiv.org/abs/2601.19519)

We reconstruct full-body 3D motion from sparse pairwise-distance (UWB) measurements between body-mounted sensors. Our model, **Wild-Poser** (WiP), is a compact, real-time Transformer that predicts 3D joint positions from noisy PWD measurements and generalizes across humans and non-human species without per-subject body measurements or shape fitting.

## Repository structure

```
webpage/    project page (index.html + assets)
```

Code is coming soon.

## Project page

The page lives in [webpage/](webpage/). To preview it locally, run `python3 -m http.server` inside `webpage/` and open http://localhost:8000.

## Citation

```bibtex
@article{abramovich2026mocap,
  title={Mocap Anywhere: Towards Pairwise-Distance based Motion Capture in the Wild (for the Wild)},
  author={Abramovich, Ofir and Shamir, Ariel and Aristidou, Andreas},
  journal={arXiv preprint arXiv:2601.19519},
  year={2026}
}
```

## Credits & license

The project page is built on the [Clarity template](https://shikun.io/projects/clarity) by Shikun Liu, licensed under CC BY-SA 4.0 (see [webpage/LICENSE](webpage/LICENSE)). Icons: [Font Awesome Free](webpage/assets/vendor/fontawesome/LICENSE.txt).
