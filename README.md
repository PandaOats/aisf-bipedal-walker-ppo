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

- Towers et al., *Gymnasium: A Standard Interface for Reinforcement Learning Environments*, 2024. [arXiv:2407.17032](https://arxiv.org/abs/2407.17032)
- Ng, Harada and Russell, *Policy Invariance Under Reward Transformations: Theory and Application to Reward Shaping*, ICML 1999
- Andrychowicz et al., *What Matters In On-Policy Reinforcement Learning? A Large-Scale Empirical Study*, 2020. [arXiv:2006.05990](https://arxiv.org/abs/2006.05990)
- [Stable-Baselines3 vectorized environments guide](https://stable-baselines3.readthedocs.io/en/master/guide/vec_envs.html)
