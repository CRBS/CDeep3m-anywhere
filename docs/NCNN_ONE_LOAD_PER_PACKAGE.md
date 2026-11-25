# Technical note: load the ncnn model once per package

Commit `f63cf5f` (2026-11-25). Affects `--backend ncnn` only; the Caffe backend is unchanged.

## Problem
CDeep3M2 cuts the input into packages (tiles of about 1012 x 1012 pixels, all z-slices of a z-block) and predicts
every augmented variant of a package separately: 8 variants for 1fm and 16 for 3fm and 5fm at `--augspeed 1`.
`caffepredict.sh` started one `ncnn_predict.py` process per variant, and every process loaded the model again.

On a GPU, loading the model (uploading the weights and creating the Vulkan pipelines) takes about **5.6 s**, while
predicting one 1012 x 1012 slice takes about **0.5 s** (Tesla P100, 1fm membrane model, measured separately).
With stacks of many slices this load is paid once per stack and hardly matters. With a **single large slice**, every
package has 1 real slice, so each variant cost about 6.7 s, of which 0.5 s was prediction: the GPU was idle about
90% of the time.

Example that showed it: one 18624 x 18677 slice (347.8 million pixels) = 361 packages, with 1fm, 3fm and 5fm at
`--augspeed 1` = 14,440 variant predictions, estimated at about 27 hours.

## Fix
* `ncnn/ncnn_predict.py`: `--data` and `--predict` take several files (pairs in the same order). The model is loaded
  once, then the files are predicted one after another. One file works exactly as before.
* `patches/cdeep3m2-67d6308-device-backend.patch` (`caffepredict.sh`): with `--backend ncnn`, one
  `ncnn_predict.py` run per package with all its variants, instead of one run per variant through GNU parallel.
  Errors still stop the package with an `ERROR` file, and the command is still logged in `<package>/cmdruns`.

The predictions themselves are unchanged: same model, same variants, same merge and ensemble steps.

## Measured (Tesla P100, Vulkan, fp32)
| Test | Before | After | Output |
|---|---|---|---|
| One real package of the large slice, 1fm, 8 variants | 53.8 s | 10.7 s (5.0x) | bit-identical (max abs diff 0.0 over 40 files) |
| 11-image mito test set, 1fm, `--augspeed 1`, whole pipeline | about 105 s | 68 s | identical segmentations (max diff 0) |
| Large slice, 1fm, per package in the full job | about 54 s | about 10 s | |

On the CPU the model load is shorter, so the gain is smaller there (not measured).

## How to patch

### Docker (recommended)
Update the repository and rebuild the image. Only the last layers change, so the rebuild takes seconds:
```
git pull
docker build --network host -f docker/Dockerfile -t cdeep3m-anywhere:gpu --build-arg JOBS=16 \
    --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu118 --build-arg TORCH_SPEC="torch==2.7.1" .
```
(Use the same tag and build arguments you built with; see [DOCKER_INSTALL.md](DOCKER_INSTALL.md) step 3.)
Jobs that are already running keep the old image until they finish.

### Singularity / Apptainer
Rebuild the Docker image as above, then the SIF, and copy it to the cluster again:
```
singularity/build.sh                  # or: DOCKER_BUILD=1 singularity/build.sh (does both)
```

### A CDeep3M2 checkout without Docker
The patch is against the original CDeep3M2 commit `67d6308`, so restore the files it changes and apply the new
version, then copy the new `ncnn_predict.py`:
```
cd cdeep3m2
git checkout 67d6308 -- caffepredict.sh configs/check_limits.py Create_overlays.py predictworker.sh runprediction.sh
patch -p1 < ../CDeep3m-anywhere/patches/cdeep3m2-67d6308-device-backend.patch
cp ../CDeep3m-anywhere/ncnn/ncnn_predict.py .
chmod +x *.sh
```

### Check that the fix is in use
```
grep -c "mapfile -t jl" /opt/cdeep3m2/caffepredict.sh      # inside the image: 1 = new version, 0 = old
```
In a prediction run, `<output>/<model>/<package>/cmdruns` then has one `ncnn_predict.py` line per package with all
variants after `--data`, and `out.log` lists each `image_stacks_vN.h5 -> .../vN/test.h5`.
