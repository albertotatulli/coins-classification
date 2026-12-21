# Two Cents on Coin Classification (and the Cost of Being Wrong)

This project tackles the recognition of euro coins from small, noisy photographs. It compares the results of a linear classifier trained on hand-crafted features with those of a pre-trained CNN adapted through transfer learning, and then introduces a cost-aware decision rule that minimizes the monetary value of misclassifications.

<p align="center">
  <img src="figures/coins_sample.png" width="80%">
</p>
<p align="center"><em>A sample of coins from the training set.</em></p>

Course project for *Machine Learning*, University of Pavia, A.Y. 2025/26. Methods, results and error analysis are discussed in detail in [`report.pdf`](report.pdf).

## Task

The dataset contains $64 \times 64$ pixel images of the eight euro coin denominations (1, 2, 5, 10, 20, 50 cents, 1 and 2 euros), with 100 training and 20 test images per class. The pictures vary in noise, lighting and background, and the coins can appear in any orientation and with the national side of any issuing country. Besides classifying the coins correctly, the project also addresses the task of building a model that minimizes the value of misclassification, that is, the mean absolute difference between the predicted and the true face value.

## Approach
The project is developed in three steps:
1. **Logistic regression.** A logistic regression model is trained on three hand-crafted features (color histogram, edge direction histogram and RGB co-occurrence matrix). The best feature combination and hyperparameters are selected through a grid search with 5-fold cross-validation, and the model is then pushed further with offline data augmentation.
2. **Transfer learning.** A ResNet18 pre-trained on ImageNet is adapted to the task by first training a new classification head and then fine-tuning the whole network. On top of this baseline, we test on-the-fly data augmentation and deeper classification heads.
3. **Cost-optimal decision rule.** Instead of training a new model, we reuse the probabilities $\hat{p}_j$ estimated by the classifiers and replace the usual rule, which assigns each coin to its most probable class, with the one that minimizes the expected cost,

   ```math
   h(\mathbf{x}) = \underset{c}{\arg\min} \sum_{j} \hat{p}_j \, \lvert v_c - v_j \rvert,
   ```

   where $v_c$ is the face value of class $c$. For comparison, we also train a model that directly minimizes the expected cost.

## Results
Besides the test accuracy, the models are evaluated through the **mean misclassification cost** (MMC), defined as the average absolute difference between the true and the predicted face value over the test set,

$$
\mathrm{MMC} = \frac{1}{\lvert \text{test} \rvert} \sum_{k \in \text{test}} \lvert v_k - \hat{v}_k \rvert ,
$$

so that correctly classified coins contribute zero. The table below summarizes the main results.

<div align="center">

| Model | Test accuracy | MMC |
|---|---|---|
| Logistic regression (rotation augmentation) | 62.5% | 0.1672 € |
| Logistic regression + cost-optimal rule | 56.2% | 0.1588 € |
| ResNet18, fine-tuned + augmentation | **95.6%** | **0.0078 €** |

</div>

The logistic regression relies heavily on color: it easily tells copper, gold-colored and bimetallic coins apart, but struggles to distinguish the denominations within each of these groups, especially among the copper ones. The fine-tuned CNN makes only 7 errors out of 160, and every one of them stays within the correct group. Adopting the cost-optimal decision rule lowers the MMC of the logistic regression at the price of a lower accuracy. For the CNN, whose predictions are already very accurate, the two rules give identical results, as expected.

<table>
  <tr>
    <td width="50%" align="center"><img src="figures/cm_logreg_rot.png" width="100%"></td>
    <td width="50%" align="center"><img src="figures/cm_cnn_aug.png" width="100%"></td>
  </tr>
  <tr>
    <td align="center"><b>Logistic regression</b> with random rotations as transforms for offline data augmentation: 62.5% test accuracy, MMC of 0.1672 €</td>
    <td align="center"><b>ResNet18</b>, fine-tuned with on-the-fly data augmentation: 95.6% test accuracy, MMC of 0.0078 €</td>
  </tr>
</table>

<p align="center"><em>Confusion matrices of the best configurations of the two models, with each coin assigned to its most probable class.</em></p>

## Repository structure

```
.
├── 01_logistic_regression.ipynb
├── 02_cnn_transfer_learning.ipynb
├── report.pdf
├── figures/                     # figures used in this README
├── requirements.txt
└── .gitignore
```

## Data and usage

The dataset was provided by the course and is **not redistributed**. Place it in `data/coins/` with `train/` and `test/` subfolders, one folder per class (`001`, `002`, ..., `200`), then:

```bash
pip install -r requirements.txt
jupyter notebook
```

Notebook 1 runs on CPU. Notebook 2 needs a GPU in practice. On Google Colab, mount your Drive and set `DATA_ROOT_DIR` to the dataset folder.