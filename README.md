# Bipedal Walker: PPO with Potential-Based Reward Shaping

Trains a PPO agent ([Stable-Baselines3](https://stable-baselines3.readthedocs.io/)) to walk in Gymnasium's `BipedalWalker-v3`, and tests whether potential-based reward shaping makes training faster and more stable.

## The idea

The shaping wrapper in [`potential.py`](potential.py) adds `alpha * (gamma * phi(s') - phi(s))` to each reward, where `phi` rewards forward velocity and penalizes tilting the hull. Potential-based shaping provably keeps the same optimal policy (Ng, Harada and Russell, 1999), so it can only change how the agent learns, not what it should learn.

Both setups use 4 parallel environments, observation and reward normalization, and the same PPO hyperparameters (see [`train.py`](train.py)).

## Results

![Mean episode length during training](docs/episode_length.png)

Episode length is the fairest training-time comparison, since shaped rewards aren't on the same scale as the real reward. Both agents learn to walk the full course, but the baseline's episodes get much shorter late in training, meaning it starts falling again, while the shaped agent stays stable.

Evaluation on the real, unshaped reward over 20 episodes:

| Run | Mean reward | Std dev |
| --- | ---: | ---: |
| Baseline | 228.5 | 109.8 |
| Shaping v1 | 273.6 | 66.3 |
| Shaping v3 | **284.1** | **35.0** |

Later versions (v2 to v9) were further experiments with the shaping setup; v6 collapsed to a mean of 44.8. Trained models are in `runs/`, and sample rollouts are in `videos/`.

## Run

```sh
pip install -r requirements.txt
python train.py                   # set RUN_NAME at the top of the file
tensorboard --logdir runs/tb
python eval_video.py              # record a rollout for a trained run
```

## References
@article{towers2024gymnasium,
  title={Gymnasium: A Standard Interface for Reinforcement Learning Environments},
  author={Towers, Mark and Kwiatkowski, Ariel and Terry, Jordan and Balis, John U and De Cola, Gianluca and Deleu, Tristan and Goul{\~a}o, Manuel and Kallinteris, Andreas and Krimmel, Markus and KG, Arjun and others},
  journal={arXiv preprint arXiv:2407.17032},
  year={2024}
}

https://stable-baselines3.readthedocs.io/en/master/guide/vec_envs.html

Potential based rewards (Improve: learning speed)(same optimal solution but avoids local minima)
@inproceedings{10.5555/645528.657613,
author = {Ng, Andrew Y. and Harada, Daishi and Russell, Stuart J.},
title = {Policy Invariance Under Reward Transformations: Theory and Application to Reward Shaping},
year = {1999},
isbn = {1558606122},
publisher = {Morgan Kaufmann Publishers Inc.},
address = {San Francisco, CA, USA},
booktitle = {Proceedings of the Sixteenth International Conference on Machine Learning},
pages = {278–287},
numpages = {10},
series = {ICML '99}
}


@misc{andrychowicz2020mattersonpolicyreinforcementlearning,
      title={What Matters In On-Policy Reinforcement Learning? A Large-Scale Empirical Study}, 
      author={Marcin Andrychowicz and Anton Raichuk and Piotr Stańczyk and Manu Orsini and Sertan Girgin and Raphael Marinier and Léonard Hussenot and Matthieu Geist and Olivier Pietquin and Marcin Michalski and Sylvain Gelly and Olivier Bachem},
      year={2020},
      eprint={2006.05990},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2006.05990}, 
}