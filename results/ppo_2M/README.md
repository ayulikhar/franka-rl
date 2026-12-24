# PPO after the fingertip and hand-orientation fixes

**Test result: 51% success on 100 unseen starts**, using the best model at about 2 million steps.
One training run (seed 0), trained in Colab with `notebooks/train_ppo_colab.ipynb`.

![Success rate up to about 2M steps](success_to_2M.png)

## Continued training

These scores come from the episodes used to pick the best model, so they are not test results.

| Steps | Success |
|---:|---:|
| 2,129,920 | 47% |
| 2,236,416 | 49% |
| 2,342,912 | 47% |
| 2,449,408 | 52% |
| 2,555,904 | 43% |
| 2,662,400 | 40% |

The model from the continued run has not been tested on the unseen starts, and model files are not in the repository yet.
