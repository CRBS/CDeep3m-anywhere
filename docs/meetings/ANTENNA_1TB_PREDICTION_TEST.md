# Full-volume prediction test: membranes in a 1.2 TB SBEM antenna volume

**Date:** 2026-12-08

Meeting document. Status: method chosen on slice 0, checked on a deep slice, tools written and tested on 5 whole
slices; **the run over all 1622 slices has not been started**, and the runtime in section 5 is an estimate. All runs: CDeep3M-anywhere Docker image
(`cdeep3m-anywhere:gpu`), ncnn backend on Vulkan, one NVIDIA Tesla P100 (16 GB).

The earlier test on a 3View volume is in [FULL_SIZE_PREDICTION_TEST.md](FULL_SIZE_PREDICTION_TEST.md); this
document follows the same steps, but the data needed a different model and preprocessing.

Contents
1. [The data](#1-the-data)
2. [Choosing the model and preprocessing on slice 0](#2-choosing-the-model-and-preprocessing-on-slice-0)
3. [The brightness changes through the volume](#3-the-brightness-changes-through-the-volume)
4. [Streaming the slices instead of downloading 1.2 TB](#4-streaming-the-slices-instead-of-downloading-12-tb)
5. [Runtime and disk](#5-runtime-and-disk)
6. [All 1622 slices](#6-all-1622-slices)
7. [Open points for discussion](#7-open-points-for-discussion)

All commands run from the repository root:

```
export WORK=/home/wawong/antenna1tb       # about 200 GB for the full run (section 5)
export IMAGE=cdeep3m-anywhere:gpu
export URL=https://cildata.crbs.ucsd.edu/media/images/57579/Su-June2018Antenna2-SBEM-corrected.bin1.16bit.mrc
```

## 1. The data

| | |
|---|---|
| Source | Cell Image Library, image 57579 |
| File | `Su-June2018Antenna2-SBEM-corrected.bin1.16bit.mrc` (1,219,333,586,364 bytes, 1.22 TB) |
| Size | 20995 x 17903 pixels x 1622 slices, 751,746,970 bytes per slice |
| Data type | 16-bit signed integer (MRC mode 1), no extended header |
| Pixel size | 5.51 nm in x and y, 40 nm between slices (from the MRC header) |
| Content | SBEM of an insect antenna: a ring of cells and sensory structures around a central cavity, in resin |

The header can be read without downloading the file (the server answers range requests):

```
curl -s -r 0-1023 $URL | od -An -t d4 -N 16      # nx ny nz mode
```

The test slice used in section 2 (`testdata2/temp.000.tif`, 752 MB) is **slice 0, flipped up-down**: it was
written by IMOD's `mrc2tif`, which flips the image. Checked by comparing it with slice 0 fetched by range
request (identical after the flip). The tools in section 4 flip the same way.

## 2. Choosing the model and preprocessing on slice 0

Slice 0 has a flat gray border frame (15% of the image) and the tissue covers only 19% of what is inside it. For
the tests, a 5120 x 5120 crop inside the tissue (x 7440-12560, y 8940-14060) was prepared and predicted with
1fm (`--augspeed 1`).

**Models.** The model from the earlier test does not fit this tissue. Five pre-trained models from the
[CDeep3M model zoo](https://cdeep3m.crbs.ucsd.edu/home/pre_trained_models) were tried (1fm, full enhancement):

![Five models on the test crop, 1fm](images/antenna_1tb/models_compare.jpg)

| Model (CIL number) | Trained at | Shrinks tried | Result |
|---|---|---|---|
| SBEM membranes, resize augm. (50692), the earlier test's model | 5 nm | 4x, 5x, 6x, 10x | large patches over cytoplasm at every factor |
| SBEM and ssTEM mitochondria (50681) | 4.8 nm | 2x, 3x, 5x, 10x | 2x: organelle-sized ovals, not confirmed |
| SBEM and TEM membranes, Aug-110 (50789), newest | 5 nm | 2x, 5x | 5x: cell outlines in about half the crop |
| Synaptic vesicles (50821) | 4 nm | 2x, 5x | specks in the resin gaps only |
| **SEM/TEM membranes (50673), oldest** | ~5 nm | 4x, 5x, 6x | **best, see below** |

The model zoo has no nuclei model.

**Contrast.** Three inputs at 5x with 50789 and 50673 (1fm): full enhancement (stretch, denoise, stretch as in
the earlier test), 8-bit only, and contrast stretch only (1..99 percentile, no denoising):

![Three inputs x two models](images/antenna_1tb/contrast_models.jpg)

*Rows: full enhancement, 8-bit only, stretch only. Columns: 50789, 50673. All panels show the enhanced image
under the green, so only the prediction differs.*

8-bit only gives almost nothing (the image is flat: 98% of the pixels between gray levels 119 and 165). The
choice was **50673 with stretch only**.

**1fm, 3fm and 5fm.** With 50673 on the stretch-only input, 3fm and 5fm draw thin cell outlines over the whole
crop, while 1fm adds large patches; the shrink factor (4x, 5x, 6x) hardly matters for 3fm and 5fm:

![50673, stretch only: 1fm, 3fm, 5fm and combined at 4x, 5x, 6x](images/antenna_1tb/m50673_shrink_grid.jpg)

| Shrink | 1fm >= 128 | 3fm >= 128 | 5fm >= 128 | combined >= 128 |
|---|---|---|---|---|
| 4x | 35% | 10% | 12% | 12.8% |
| 5x | 35% | 10% | 11% | 12.2% |
| 6x | 31% | 11% | 10% | 11.1% |

**Chosen method:** model 50673, **5x shrink, contrast stretch without denoising, 1fm + 3fm + 5fm combined**.

**The brightness must be fixed, not taken from each image.** The 8-bit conversion and the percentile stretch
take their range from the image itself. Run on the whole tissue area of slice 0 (x 5600-14720, y 6700-16290,
which includes empty resin), the same cells came out about 30 gray levels darker than in the crop (mean 78
instead of 107), and the model then marked large false patches (5fm: 18% instead of 11%). Mapping a fixed 16-bit
window, the one the crop had received, fixed it:

```
prepare_for_model.py --shrink 5 --window -16207 -13532 <input> <output>    # 16-bit -16207..-13532 -> 0..255
```

On the same area the result then matches the crop (combined: 11.9% >= 128, crop 12.2%). Whole tissue area of
slice 0 (179 s for 1fm + 3fm + 5fm):

![Slice 0, tissue area: input and combined prediction](images/antenna_1tb/slice0_tissue_overlay.jpg)

Cell outlines and the outer edge of the tissue are traced over the whole area. Weaker: cells along the left edge
and some large cells on the right are only partly outlined; one very dark cell in the centre is filled in.

## 3. The brightness changes through the volume

Every 100th slice was fetched (range requests) and measured: the median of the tissue and of the resin, found by
an Otsu threshold on a 16x reduced copy without the border frame.

| Slice | Resin | Tissue | Resin - tissue | Tissue, % of slice |
|---|---|---|---|---|
| 0 | -13316 | -15187 | 1871 | 19 |
| 100 | -13448 | -15285 | 1837 | 19 |
| 200 | -13250 | -15077 | 1827 | 26 |
| 300 | -13295 | -15056 | 1761 | 29 |
| 400 | -13250 | -15008 | 1758 | 32 |
| 500 | -13437 | -15195 | 1758 | 35 |
| 600 | -13405 | -15089 | 1684 | 33 |
| 700 | -13148 | -14784 | 1636 | 36 |
| 800 | -13108 | -14688 | 1580 | 38 |
| 900 | -12727 | -14372 | 1645 | 46 |
| 1000 | -13772 | -15158 | 1386 | 57 |
| 1100 | -14163 | -15776 | 1613 | 49 |
| 1200 | -14640 | -16114 | 1474 | 61 |
| 1300 | -15171 | -16674 | 1503 | 60 |
| 1400 | -15431 | -17047 | 1616 | 55 |
| 1500 | -14822 | -16374 | 1552 | 54 |
| 1621 | -15111 | -16603 | 1492 | 51 |

The resin moves by more than 2000 (from -12727 to -15431), close to the width of the whole window (2675). With
slice 0's fixed window the deep slices turn black:

![Every 100th slice with slice 0's fixed window](images/antenna_1tb/brightness_drift_fixed_window.jpg)

The difference between resin and tissue stays between 1386 and 1871. So each slice is **matched to slice 0**
before the window: its tissue and resin medians (T, R) are mapped onto slice 0's (T0 = -15187, R0 = -13316),

```
v' = T0 + (v - T) * (R0 - T0) / (R - T),   then the window -16207..-13532 -> 0..255
```

Slice 1300, fixed window (left) and matched (right):

![Slice 1300: fixed window and matched brightness](images/antenna_1tb/z1300_fixed_vs_matched.jpg)

1024 x 1024 crop of the matched slice 1300 (5x), 1fm + 3fm + 5fm (58 s):

![Slice 1300 crop: input and combined prediction](images/antenna_1tb/z1300_crop_overlay.jpg)

Membranes in the sensory structures and the cell outlines are traced (17.7% >= 128). The thick dark cuticle at
the top is filled in: a new kind of false positive in the deep slices.

The tissue also grows from 19% to about 60% of the slice and moves, so one crop for all slices would be almost
the whole slice; the whole slice is predicted (3fm and 5fm need the slices aligned, so the crop could not change
from slice to slice anyway).

## 4. Streaming the slices instead of downloading 1.2 TB

Storing the volume would need 1.22 TB (the home file system has 801 GB free). The server answers HTTP range
requests, so each slice is fetched on its own (52 MB/s measured: 14.5 s per slice, about 6.5 h for all) and piped
straight into the preparation, which keeps only the small 8-bit result:

* `tools/mrc_slice_prepare.py`: reads one raw slice from stdin, flips it, finds T and R, matches them to slice 0,
  applies the window, shrinks 5x (in float; the 17903 rows are trimmed to 17900 so the factor is exactly 5) and
  writes an 8-bit TIFF of 4199 x 3580 plus a small overview PNG. Prints T and R for every slice.
* `tools/stream_prepare_mrc.sh`: reads the MRC header, loops over the slices, fetches each with `curl -r` (or reads
  it from a local file), runs the step above in the Docker image, and writes `slice.NNNN.tif`. Slices already
  written are skipped, so an interrupted run is simply started again.

```
tools/stream_prepare_mrc.sh $URL 0 4 $WORK/prepared5
# -> prepared5/slice.0000.tif ... slice.0004.tif, prepared5/overview/, prepared5/prepare.log
```

Checks: slice 0 prepared this way matches the input tested in section 2 (at most 1 gray level apart, on 1.7% of
the pixels); a second start skips all slices; 18-20 s per slice including the download.

## 5. Runtime and disk

**Estimates, not measured on this volume.** A 5-slice timing run was started and stopped early; only 1fm was
partly measured: 26 s per tile for a stack of 5 whole slices, the same as in the earlier test (26.3 s), so the
earlier test's per-slice costs are used. A whole slice at 5x (4199 x 3580) is cut into 20 tiles (the earlier
test had 16).

| Model | Each further slice, per tile (earlier test) | Per slice (20 tiles) | 1622 slices |
|---|---|---|---|
| 1fm (8 variants) | 3.8 s | 76 s | 34 h |
| 3fm (16 variants) | 7.8 s | 156 s | 70 h |
| 5fm (16 variants) | about 8 s | about 160 s | 72 h |

| Step | 1622 slices |
|---|---|
| download and prepare (`stream_prepare_mrc.sh`, 18-20 s per slice, measured) | **about 8.5 h** |
| 1fm + 3fm + 5fm prediction, incl. merging | **about 7.5 days** on one Tesla P100 |
| 3fm + 5fm only | about 6 days |

Splitting the volume over several GPUs cuts the wall time roughly by the number of GPUs (4 GPUs: about 2 days).

Disk: the prepared slices take about 6.6 MB each (11 GB in all); the model 1.1 GB. The output was not measured:
the earlier test's output was about 75 MB per slice at 10.3 Mpixel, which would be about 110 MB per slice here,
about 180 GB in all. The home file system has 801 GB free.

## 6. All 1622 slices

**1. The model** (once; 645 MB download):

```
mkdir -p $WORK && cd $WORK && curl -sL https://cildata.crbs.ucsd.edu/media/model_display/50673/SEMTEM_membranes_TrainedNet.tar | tar x
cd - && docker/run.sh $WORK bash -c "cd /data/SEMTEM_membranes_TrainedNet && for m in 1fm 3fm 5fm; do
    convert_model.sh \$m/deploy.prototxt \$m/trainedmodel/*.caffemodel \$m/ncnn; done"
export M=/data/SEMTEM_membranes_TrainedNet
```

**2. Prepare all slices** (about 8.5 h, mostly the download; detached so it survives the SSH session):

```
nohup tools/stream_prepare_mrc.sh $URL 0 1621 $WORK/prepared > $WORK/prepare.out 2>&1 &
tail -f $WORK/prepared/prepare.log
```

Then check the brightness anchors for outliers (section 7) and look through `prepared/overview/`.

**3. Predict** with 1fm, 3fm and 5fm, detached (see [DOCKER_INSTALL.md](../DOCKER_INSTALL.md) section 7 for
monitoring). It can start once all slices are prepared:

```
docker run -d --name cdeep3m-antenna --gpus 'all,"capabilities=compute,utility,graphics"' \
    --user "$(id -u):$(id -g)" --shm-size=2g -v "$WORK":/data -w /data $IMAGE \
    bash -c "runprediction.sh --models 1fm,3fm,5fm --augspeed 1 --denoise 0 --backend ncnn --device auto \
             $M /data/prepared /data/out_full > /data/out_full.log 2>&1"
tail -f $WORK/out_full/logs/prediction.log
```

Results: `out_full/ensembled/Segmented_0001.png` ... `Segmented_1622.png` (Segmented_N is slice N-1),
4199 x 3580, at 27.6 nm per pixel.

## 7. Open points for discussion

* **Pixel size.** The header gives 5.51 nm; 50673 was trained at about 5 nm, so the matching shrink factor
  would be about 1x, not 5x. 5x was chosen by looking at the results (and 4x-6x look the same); 1x was not
  tried. 1x would take about 25 times as long (months on one GPU for the volume), but should be tried on a crop.
* **No ground truth.** All judgements are visual. A few hand-labelled areas would allow a Dice score, and the
  same labels could fine-tune the model on this tissue.
* **Brightness anchors.** Found automatically per slice; the large central cavity and the gray border can shift
  them (slice 1000: resin - tissue only 1386). Before predicting, check `prepared/prepare.log` for jumps between
  neighbouring slices, for example
  `awk '/tissue/{print $3, $5}' $WORK/prepared/prepare.log` and plot or scan the two columns.
* **False positives:** the cuticle in deep slices, very dark cells filled in, objects floating in the resin.
* **One long run.** The prediction runs for days in one job; it was not tested whether `runprediction.sh`
  resumes after an interruption. Splitting into blocks (overlapping by 2 slices for 3fm/5fm) would limit the
  loss and allow several GPUs (for example on Expanse with `singularity/`).
* **Resolution of the result.** The maps are at 27.6 nm; for use with the full-resolution data they have to be
  scaled up 5x (and the 3 trimmed rows added).
