# Full-size prediction test: SBEM membrane model on a 3View volume

**Date:** 2026-11-30

Meeting document. All runs: CDeep3M-anywhere Docker image (`cdeep3m-anywhere:gpu`), ncnn backend on
Vulkan, one NVIDIA Tesla P100 (16 GB). Times are wall-clock times of the whole `runprediction.sh` job.

Contents
1. [The data](#1-the-data)
2. [A test slice with `mrc2tif -z 0,0`](#2-a-test-slice-with-mrc2tif--z-00)
3. [Why the image has to be adjusted for the model](#3-why-the-image-has-to-be-adjusted-for-the-model)
4. [The model](#4-the-model)
5. [1fm on one slice](#5-1fm-on-one-slice)
6. [1fm + 3fm + 5fm, combined](#6-1fm--3fm--5fm-combined)
7. [All 255 slices](#7-all-255-slices)
8. [Open points for discussion](#8-open-points-for-discussion)

All commands run from the repository root and keep everything in one work folder, which `docker/run.sh`
mounts at `/data` inside the container:

```
export WORK=/path/to/work          # needs about 270 GB for the full volume (section 7)
export IMAGE=cdeep3m-anywhere:gpu  # built as in docs/DOCKER_INSTALL.md step 3
```

## 1. The data

| | |
|---|---|
| Source | CCDB, project 20099, microscopy product 5194220 |
| File | `3view-stack-final-bin1.mrc` (131,352,717,484 bytes, 131 GB) |
| Size | 16051 x 16046 pixels x 255 slices |
| Data type | 16-bit signed integer (MRC mode 1) |
| Pixel size | 3.6 nm in x and y, 60 nm between slices |

Download it into the work folder (resumable with `-c`; the file is 131 GB, so this takes a while):

```
wget -c -P $WORK https://cildata.crbs.ucsd.edu/ccdb/telescience/home/CCDB_DATA_USER.portal/CCDB_DATA_USER/acquisition/project_20099/microscopy_5194220/reconstruction/3view-stack-final-bin1.mrc
ls -l $WORK/3view-stack-final-bin1.mrc     # must be 131352717484 bytes
```

## 2. A test slice with `mrc2tif -z 0,0`

`mrc2tif` is part of [IMOD](https://bio3d.colorado.edu/imod/). `-z 0,0` writes only the first slice (z = 0):

```
mkdir -p $WORK/slice0
mrc2tif -z 0,0 $WORK/3view-stack-final-bin1.mrc $WORK/slice0/temp      # -> slice0/temp.000.tif
```

Result: `slice0/temp.000.tif`, 16051 x 16046 pixels, 16-bit, 515 MB. All tests in sections 3 to 6 use this
slice.

## 3. Why the image has to be adjusted for the model

A CDeep3M model only works well on images that look like its training images: same bit depth, same pixel
size, similar contrast and noise. The raw slice differs in all three.

**8-bit.** CDeep3M works on 8-bit images; the slice is 16-bit with values from 13,577 to 32,036. It is scaled
linearly from its own minimum..maximum to 0..255.

**Pixel size.** The model is called `..._resize5_...` and its training-file list points to
`Preprocessed_enhanced_resized`: it was trained on images shrunk about 5x. At the full 3.6 nm pixel size the
structures are far larger than anything it has seen, and it finds nothing. 1fm on a 1024 x 1024 centre crop, at
several shrink factors:

| Shrink | Pixel size | Mean probability (0..255) | Pixels >= 128 |
|---|---|---|---|
| none (full size) | 3.6 nm | 7.3 | 0.02% |
| 4x | 14.4 nm | 51.7 | 0.20% |
| **5x** | **18 nm** | **80.1** | **11.6%** |
| 6x | 21.6 nm | 45.7 | 0.05% |
| 10x | 36 nm | 20.1 | 0.05% |

The response peaks clearly at 5x. Same area of tissue at each shrink factor (green = membrane probability):

![1fm overlay at 4x, 5x, 6x and 10x shrink](images/full_size_test/compare_shrink_factors.jpg)

**Contrast and noise.** The model name also says `enhanced`: CDeep3M enhances its training images by stretching
the contrast, removing noise (total-variation denoising) and stretching again (`enhance_stack.py` of CDeep3M2).
The slice is very noisy. On the 5x shrunk crop:

| Input | Mean | >= 128 | >= 192 | Confident (< 32 or >= 192) |
|---|---|---|---|---|
| 8-bit, shrunk only | 80.1 | 11.6% | 0.03% | 0.0% |
| + contrast stretch only | 2.9 | 0.06% | 0.00% | 99.3% |
| **+ contrast stretch and denoising** | 39.2 | 12.0% | **4.6%** | **74.0%** |

Only the full enhancement gives thin, confident membrane lines; contrast alone is not enough (the noise remains,
and the model goes almost silent). The denoising lowers the estimated noise from 0.070 to 0.021.

![Input, probability map and overlay for the three inputs](images/full_size_test/compare_enhancement.jpg)

*Rows: 8-bit + shrink, + contrast stretch, + full enhancement. Columns: input, probability map, overlay.*

**All three steps in one command** (`tools/prepare_for_model.py`, in the image; 15 s per slice):

```
docker/run.sh $WORK prepare_for_model.py --shrink 5 /data/slice0 /data/prepared0
# -> prepared0/temp.000.tif, 3210 x 3209 pixels, 8-bit, enhanced
```

## 4. The model

| | |
|---|---|
| Name | SBEM membranes, retrained, enhanced, resize5 (`SBEM_membranes_retrained_enhanced_resize5_70k`) |
| DOI | [10.7295/W9CDEEP3M50692](https://doi.org/10.7295/W9CDEEP3M50692) |
| Trained with | CDeep3M 1.6.3, retrained from the SEM/TEM membrane model |
| Models | 1fm (70,000 iterations), 3fm (70,000), 5fm (68,000) |

Download and unpack it into the work folder (608 MB), then convert the three Caffe models to ncnn (about 2 min):

```
curl -L -o $WORK/SBEM_membranes.tar \
    https://cildata.crbs.ucsd.edu/media/model_display/50692/SBEM_membranes_retrained_enhanced_resize5_70k.tar
tar xf $WORK/SBEM_membranes.tar -C $WORK && rm $WORK/SBEM_membranes.tar

export M=/data/SBEM_membranes_retrained_enhanced_resize5_70k
docker/run.sh $WORK bash -c "cd $M && for m in 1fm 3fm 5fm; do
    convert_model.sh \$m/deploy.prototxt \$m/trainedmodel/*.caffemodel \$m/ncnn; done"
```

The ncnn models were checked against the original Caffe on a 1024 x 1024 crop of this data: 7 of 1,048,576
pixels differ (Dice 1.0000). On that crop ncnn took 25 s and Caffe on CUDA 159 s (prediction step 10.5 s vs
142.9 s).

## 5. 1fm on one slice

```
docker/run.sh $WORK runprediction.sh --models 1fm --augspeed 1 --denoise 0 --backend ncnn --device auto \
    $M /data/prepared0 /data/out_1fm
```

* `--denoise 0`: the model was trained with CDeep3M 1.x (and the image is already denoised by
  `prepare_for_model.py`).
* `--augspeed 1`: all 8 augmented variants for 1fm (best quality).
* Results: `out_1fm/ensembled/Segmented_0001.png` (probability map) and `out_1fm/overlay/overlay_0001.png`.

| Step | Time |
|---|---|
| `prepare_for_model.py` | 15 s |
| 1fm prediction (16 tiles x 8 variants, incl. merging and overlay) | 188 s |

| Mean | >= 128 | >= 192 | Confident (< 32 or >= 192) |
|---|---|---|---|
| 40.7 | 12.9% | 5.8% | 75.3% |

![1fm overlay of the whole slice](images/full_size_test/overlay_1fm.jpg)

Nuclear envelopes, cell boundaries and small membrane outlines are traced as thin continuous lines. False
positives: a soft fill on dense patches inside about 8 nuclei, one cell near the top centre filled almost
completely, and one square-edged patch (a tile-border effect).

## 6. 1fm + 3fm + 5fm, combined

```
docker/run.sh $WORK runprediction.sh --models 1fm,3fm,5fm --augspeed 1 --denoise 0 --backend ncnn --device auto \
    $M /data/prepared0 /data/out_3models
```

`out_3models/ensembled/Segmented_0001.png` is the average of the three models; each model's own map is in
`out_3models/1fm/`, `3fm/`, `5fm/`.

| Step | Time |
|---|---|
| 1fm (8 variants per tile) | 178 s |
| 3fm (16 variants per tile) | 234 s |
| 5fm (16 variants per tile) | 242 s |
| combining and overlay | 4 s |
| **total** | **665 s (11 min)** |

| Probability map | Mean | >= 128 | >= 192 | Confident (< 32 or >= 192) |
|---|---|---|---|---|
| 1fm alone | 40.7 | 12.9% | 5.8% | 75.3% |
| 3fm alone | 40.5 | 13.1% | 7.6% | 79.2% |
| 5fm alone | 24.1 | 6.0% | 2.8% | 83.6% |
| **combined 1fm + 3fm + 5fm** | 35.1 | 9.2% | 3.8% | 74.3% |

Masks at >= 128, 1fm alone against combined: Dice 0.716. 5.0% of the image is marked by 1fm but not by the
combination, 1.3% the other way round: combining mainly removes detections.

![1fm alone (left) and combined (right)](images/full_size_test/compare_1fm_vs_combined.jpg)

![Zoom on the left nucleus: 1fm alone (left) and combined (right)](images/full_size_test/compare_1fm_vs_combined_zoom.jpg)

* The patches inside the nuclei become much weaker (mostly below 128); the filled cell near the top centre and
  the square-edged patch are reduced.
* Nuclear envelopes and cell boundaries stay as before.
* Some weak membrane lines get fainter too (the cost of averaging).

Combined overlay of the whole slice:

![Combined 1fm + 3fm + 5fm overlay of the whole slice](images/full_size_test/overlay_combined_1fm3fm5fm.jpg)

On a single slice 3fm and 5fm see the same slice repeated as their neighbours. On the full volume they see the
real neighbouring slices, which is what they were trained for.

## 7. All 255 slices

**1. Extract all slices** (without `-z`, `mrc2tif` writes one file per slice):

```
mkdir -p $WORK/slices
mrc2tif $WORK/3view-stack-final-bin1.mrc $WORK/slices/slice     # -> slices/slice.000.tif ... slice.254.tif
```

This needs another 131 GB (255 x 515 MB). With less disk, convert and prepare in chunks and delete the large
files as you go, for example 32 slices at a time:

```
for a in $(seq 0 32 254); do
  b=$(( a+31 < 254 ? a+31 : 254 ))
  mkdir -p $WORK/chunk
  mrc2tif -z $a,$b $WORK/3view-stack-final-bin1.mrc $WORK/chunk/slice     # file numbers = z, so names continue
  docker/run.sh $WORK prepare_for_model.py --shrink 5 --jobs 4 /data/chunk /data/prepared
  rm -rf $WORK/chunk
done
```

**2. Prepare all slices** (8-bit, 5x shrink, enhancement; skip if the chunk loop above was used):

```
docker/run.sh $WORK prepare_for_model.py --shrink 5 --jobs 4 /data/slices /data/prepared
# -> prepared/slice.000.tif ... slice.254.tif, 3210 x 3209 each, about 2.6 GB in total
```

Each slice is scaled and enhanced on its own, as for the test slice.

**3. Predict all slices with 1fm, 3fm and 5fm.** Run it detached, so it keeps running when the SSH session
closes (see [DOCKER_INSTALL.md](../DOCKER_INSTALL.md) section 7 for monitoring):

```
docker run -d --name cdeep3m-full --gpus 'all,"capabilities=compute,utility,graphics"' \
    --user "$(id -u):$(id -g)" --shm-size=2g -v "$WORK":/data -w /data $IMAGE \
    bash -c "runprediction.sh --models 1fm,3fm,5fm --augspeed 1 --denoise 0 --backend ncnn --device auto \
             $M /data/prepared /data/out_full > /data/out_full.log 2>&1"
tail -f $WORK/out_full/logs/prediction.log      # progress; docker ps shows whether it still runs
```

Results: `out_full/ensembled/Segmented_0001.png` ... `Segmented_0255.png` (combined probability maps, 3210 x 3209)
and `out_full/overlay/`.

**Runtime estimate** (one Tesla P100):

Measured on a stack of 5 prepared slices (copies of the test slice; the content does not change the speed)
and compared with the single-slice runs, which separates the fixed cost per tile (loading the model) from the
cost of every further slice:

| Model | Per tile, 1 slice | Per tile, 5 slices | Each further slice, per tile | Per slice (16 tiles) | 255 slices |
|---|---|---|---|---|---|
| 1fm (8 variants) | 11.1 s | 26.3 s | 3.8 s | 61 s | **4.3 h** |
| 3fm (16 variants) | 14.6 s | 45.8 s | 7.8 s | 125 s | **8.9 h** |
| 5fm (16 variants) | 15.1 s | about 47 s * | about 8 s | about 129 s | **about 9.1 h** |

\* 5fm was taken as 3% slower than 3fm, as in the single-slice runs (242 s vs 234 s); its own 5-slice timing
was still running when this was written.

| Step | 255 slices |
|---|---|
| `mrc2tif` (all slices) | not measured; depends on the disk (131 GB to write) |
| `prepare_for_model.py`, 4 in parallel (15 s per slice) | about 20 min |
| 1fm + 3fm + 5fm prediction, incl. merging and overlays | **about 23 h** on one Tesla P100 |
| 1fm only | about 4.5 h |

Prediction is the GPU part (about 0.5 s per slice, tile and variant). Splitting the volume over several GPUs
(for example 4 V100s on one Expanse node, about 64 slices each) cuts the wall time roughly by the number of
GPUs; 3fm and 5fm then lose the neighbouring slices at each block border, so let the blocks overlap by 2 slices.

## 8. Open points for discussion

* **No ground truth.** The quality judgement above is visual. A few hand-labelled membrane areas on this data
  would allow a Dice score and a fair choice of shrink factor and enhancement.
* **Shrink factor.** 5x was best among 4x, 5x, 6x and 10x on one crop. The model's original pixel size (from
  its authors) would confirm it.
* **Remaining false positives** inside nuclei. Options: the full volume (3fm/5fm with real neighbours), a
  threshold, or removing filled areas and keeping thin lines afterwards.
* **Resolution of the result.** The maps are at 18 nm (5x shrunk). For use with the full-resolution data they
  have to be scaled back up 5x.
* **Where to run.** On Expanse the volume can be split into several jobs on several V100s (`singularity/`).
