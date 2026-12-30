# What moves when a magnet turns?

[Read the notebook](Spin-Rotation.ipynb) · [Run in Colab](https://colab.research.google.com/github/chandan3108/Spin-Study-Notebook/blob/main/Spin-Rotation.ipynb)

Rotate every spin in a magnet together. In the model studied here, the energy stays the same. Does a neural network that predicts the energy know that?

## Why I tried this after REM

In [REM](https://github.com/chandan3108/REM), I tested whether an attention model could find the latest instruction in a set of memories. When the records were sorted by time, a model could get every answer right by relying partly on row position. Moving a record to another row exposed the problem. Its timestamp was still the same, so the answer should have stayed the same too.

That left me wondering how much of a symmetry a model can learn from examples, and when it makes sense to build the symmetry into the model itself. I chose a small magnet because I could calculate the correct energy directly and explain exactly why a rotation should leave it unchanged.

The two problems involve different symmetries. REM rearranges records. Here the lattice sites stay fixed while every spin turns through the same angle around the same axis. The test is the same in spirit. Take one example, change something that should be irrelevant, and compare the two predictions.

## The experiment

I trained three single-head attention models to predict energy per site on a 4 × 4 periodic Heisenberg lattice. Each site can attend to all 15 other sites. The model has to learn which four neighbours matter.

| Model | What changes | Test RMSE | Rotated test RMSE | Prediction drift |
| --- | --- | ---: | ---: | ---: |
| Unrestricted | Learns two full matrices | 0.011 | 0.011 | 0.011 |
| Augmented | Sees a fresh joint rotation during training | 0.0051 | 0.0051 | 0.0031 |
| Constrained | Uses scaled dot products throughout | 0.0047 | 0.0047 | 8.9 × 10⁻¹⁷ |

**Test error** measures how far predictions are from the known energy. **Drift** measures how much a prediction changes when the same configuration is rotated. Both use root mean square differences, averaged over three training seeds on one split.

The first row shows why the distinction matters. The two test errors agree to the precision shown, yet the predictions move by about as much as the typical prediction error. Comparing averages alone would have missed that.

Augmentation reduced drift. The constrained model brought it down to floating-point precision because rotating two vectors together preserves their dot product. Its hidden vectors rotate with the spins (*equivariance*), while its energy prediction stays fixed (*invariance*).

## When should the answer change?

The last cell adds an external magnetic field. Turning the spins while holding the field fixed can change the energy. Turning the field along with the spins preserves it. This is the counterpart to changing timestamps in REM, where a different instruction really can become the newest one.

## Reproduce the results

Open the notebook in Colab and select **Run all**, or run the following in a Python environment from the repository root.

```sh
python -m pip install torch==2.12.0 jupyterlab
python -m jupyterlab Spin-Rotation.ipynb
```

The saved run used PyTorch 2.12.0 on CPU with 64-bit floats. The notebook generates 48 training configurations and 128 test configurations, with 16 rotations per test case. No dataset or GPU is required.

This is a small study of symmetry using synthetic spins. The 2,048 rotation comparisons share 128 base configurations, and the constrained model has fewer parameters. The accuracy differences alone don't establish which model would perform best on other systems.
