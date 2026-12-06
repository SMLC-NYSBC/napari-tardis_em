# Changelog

All notable changes to napari-tardis-em, newest first. Click a version to open it. Versions follow
[Semantic Versioning](https://semver.org/).

📊 measured result · ✨ new · 🔧 changed · 🐛 fixed · 🗑️ removed · ⏳ deprecated · ⚠️ known issue · 📝 docs

<!-- Unreleased changes go in a block like the ones below, with the summary <b>Unreleased</b>,
     above the newest release. At release, rename it to <b>X.Y.Z (YYYY-MM-DD)</b>. -->

<details open>
    <summary><b>0.3.26 (2026-12-06)</b></summary>

* **📦 General:**
  * *🔧 Changed*:
    * Python 3.14 or newer is required (was 3.10 or newer).
    * The plugin uses qtpy with PyQt6 instead of PyQt5, because napari 0.10 dropped PyQt5. Requires
      PyQt6 6.7.0 or newer.
    * Requires `tardis_em` 0.3.37 and `tardis_em_analysis` 0.3.26 or newer.
* **📂 Reader:**
  * *🐛 Bugfixes*:
    * 8-bit Amira images open without the one-voxel shift along x (fixed in `tardis_em` 0.3.37).
* **🏋️ Training:**
  * *✨ New*:
    * Checkpoints store the training pixel size, so prediction with `tardis_em` 0.3.37 rescales
      images to it by default.
  * *🐛 Bugfixes*:
    * 3D training built a 2D network (`2gcl`) with the default settings.
* **🔮 Prediction:**
  * *⚠️ Known issues*:
    * "Predict Instances..." in Predict TARDIS CNN, Predict Membrane 2D, Predict Membrane 3D and
      Predict Actin 3D fails with `TypeError`, since 0.3.10. These widgets call `postprocess_DIST`
      (and some call `clean_up`) with argument names that `tardis_em` 0.3.10 renamed.
* **📏 Fiber analysis:**
  * *⚠️ Known issues*:
    * "Save as Amira/CSV" fails with `TypeError` when it saves a CSV file from a layer with computed
      values, since 0.3.18 (`str.startswith` is given a list).
    * The "Inter. Lattices" buttons do nothing yet.
* **🔬 TIRF analysis:**
  * *⚠️ Known issues*:
    * "Save ROI" opens a save dialog but writes nothing.

</details>

<details>
    <summary><b>0.3.25 (2026-08-02)</b></summary>

* **📏 Fiber analysis:**
  * *🐛 Bugfixes*:
    * The histograms reported a wrong full width at half maximum (FWHM): the left edge was taken as
      half the peak position. FWHM is now measured on a kernel density estimate (with the bandwidth
      rule of R's `bw.nrd0`), so it no longer depends on the number of bins. The curve is drawn on
      the plot, and the label stays inside it.

</details>

<details>
    <summary><b>0.3.24 (2026-03-30)</b></summary>

* **📦 General:**
  * *🔧 Changed*:
    * Requires `tardis_em` 0.3.22 or newer and `tardis_em_analysis` 0.3.24 or newer (both were
      pinned to exactly 0.3.22).
* **🔬 TIRF analysis:**
  * *✨ New*:
    * "Filter by Length" field, default 100 (was a fixed 100).
  * *🔧 Changed*:
    * The batch output file is `<name>_analyse_batch_file.csv` (was
      `<name>_analyse_dim_<channel>.csv`).
  * *🐛 Bugfixes*:
    * "Batch F." used the current frame's filaments for every frame. It now switches to each frame,
      without saving automatically while it switches.
  * *🗑️ Removed*:
    * The DIST threshold field (now fixed at 0.5) and the separate mask line thickness. One
      thickness is used for image and mask.

</details>

<details>
    <summary><b>0.3.23 (2025-11-15)</b></summary>

* **🔬 TIRF analysis:**
  * *🔧 Changed*:
    * Changing "Segment on channel" reloads the image and shows that channel, with the contrast
      range of that channel.
  * *🐛 Bugfixes*:
    * "Batch F." looked for the per-frame result files without the `.csv` extension.

</details>

<details>
    <summary><b>0.3.22 (2025-10-14)</b></summary>

* **📦 General:**
  * *🔧 Changed*:
    * Requires exactly `tardis_em` 0.3.22 and `tardis_em_analysis` 0.3.22.
* **📏 Fiber analysis:**
  * *🗑️ Removed*:
    * Debug text printed to the terminal when adding points or plotting histograms.

</details>

<details>
    <summary><b>0.3.20 (2025-10-01)</b></summary>

* **📦 General:**
  * *🔧 Changed*:
    * The analysis code comes from the new `tardis_em_analysis` package. Requires exactly
      `tardis_em` 0.3.20 and `tardis_em_analysis` 0.3.20.
    * Numbers with a decimal comma (for example "0,5") are accepted in training, prediction and
      analysis fields.
    * Package metadata: the PyPI description comes from `README.rst`, a project URL was added, and
      the wrong "BSD License" classifier was removed.
* **🔬 TIRF analysis:**
  * *✨ New*:
    * "Batch F." analyses every frame of a movie into one combined CSV file.
  * *🔧 Changed*:
    * "Segment on channel" (a number) replaces a checkbox and a number. Prediction always uses that
      channel, with the contrast inverted for channels other than 0. The buttons are now
      "Single F.", "Movie" and "Save csv".
    * File dialogs open in the previous folder.
  * *⚠️ Known issues*:
    * "Save ROI" opens a save dialog but writes nothing.

</details>

<details>
    <summary><b>0.3.19 (2025-09-01)</b></summary>

* **🔬 TIRF analysis:**
  * *✨ New*:
    * "Analyse on analysis channel" segments on another channel of an `.nd2` file.
    * "Normalize image" analysis option.
  * *🔧 Changed*:
    * More compact layout. The pixel size label reads "[nm]".
  * *🗑️ Removed*:
    * "Show Instances if possible": instances are always shown when found.
* **📏 Fiber analysis:**
  * *🐛 Bugfixes*:
    * Cancelling the manual point dialog no longer fails.
    * "Cut Sphere" drops pieces left with a single point.

</details>

<details>
    <summary><b>0.3.18 (2025-08-01)</b></summary>

* **📦 General:**
  * *🔧 Changed*:
    * Requires `tardis_em` 0.3.18 or newer.
* **📏 Fiber analysis:**
  * *✨ New*:
    * "Cut Sphere" filter: keeps the points between a minimum and a maximum distance from the last
      selected point, in a new `<name>_cut_sphere` layer.
  * *🔧 Changed*:
    * Computed values have a "Score_" or "Label_" prefix (for example `Score_Length`).
      "Save as Amira/CSV" writes a CSV file per point with all values, and Amira files with segment
      labels and scores.
  * *🐛 Bugfixes*:
    * The parent and child ID columns of the branching export were swapped.
    * Manually added points used X, Y, Z order instead of napari's Z, Y, X.

</details>

<details>
    <summary><b>0.3.15 (2025-07-02)</b></summary>

* **📦 General:**
  * *🔧 Changed*:
    * Requires `tardis_em` 0.3.15 or newer.
* **📏 Fiber analysis:**
  * *✨ New*:
    * "Inter. Ends" gives each filament end's distance and angle to the nearest filament, with
      "End Inter. dist." and "End Inter. angle" filters.
    * "Cluster fibers" and "Cluster ends", and a dialog to add a point by its X, Y and Z
      coordinates.
    * "Hist. Bins", "Layer type" (Points or Filament) and "Add point [auto]" (Manually or Auto).
  * *⚠️ Known issues*:
    * The "Inter. Lattices" buttons do nothing yet.
* **🔮 Prediction:**
  * *🔧 Changed*:
    * Predict Microtubules 3D: the default "Normalization pixel size" is 25.0 Å (was none).

</details>

<details>
    <summary><b>0.3.14 (2025-06-20)</b></summary>

* **📦 General:**
  * *🔧 Changed*:
    * Requires `tardis_em` 0.3.14 or newer.
    * The point property "ids" is renamed "ID".
  * *🐛 Bugfixes*:
    * Warnings when changing the colour of a layer.
* **📏 Fiber analysis:**
  * *✨ New*:
    * "Fiber analysis" widget: filters by length, curvature, tortuosity and distance to an object.
      Length, end distance, curvature and tortuosity each have Compute, Plot (a histogram with the
      FWHM) and Save. It adds centrosome points, saves Amira or CSV files, and colours layers by
      computed values.
* **🔮 Prediction:**
  * *✨ New*:
    * "Normalization pixel size [A]" field in Predict Microtubules 3D, Predict Membrane 2D and 3D,
      and Predict Actin 3D.
  * *🐛 Bugfixes*:
    * Predict TARDIS CNN did not pass its normalization value to the predictor.

</details>

<details>
    <summary><b>0.3.12 (2025-04-07)</b></summary>

* **📦 General:**
  * *🔧 Changed*:
    * Requires `opencv-python`.
    * Redrawn point layers keep the camera position, zoom and point size, and show points outside
      the current slice.
* **🔬 TIRF analysis:**
  * *✨ New*:
    * "TIRF analysis" widget (TIRF: total internal reflection fluorescence). It runs workflow
      prediction on movies and `.nd2` files, analyses frames and movies with selectable measures
      (length, curvature, tortuosity, intensity, channel correlation), corrects drift with
      "Stabilize movie", and edits filaments.
* **✏️ Fiber Edit:**
  * *🔧 Changed*:
    * The "Fiber analysis" widget is renamed "Fiber Edit". Its keyboard shortcuts override existing
      ones.
* **🔮 Prediction:**
  * *🗑️ Removed*:
    * "Predict Microtubules TIRF" from the menu (its code stays).

</details>

<details>
    <summary><b>0.3.10 (2025-01-07)</b></summary>

* **📦 General:**
  * *🔧 Changed*:
    * Requires `tardis_em` 0.3.10 or newer.
* **📂 Reader:**
  * *✨ New*:
    * Opens Amira `.am` files: ASCII spatial graphs as filament layers, binary files as images.
* **✏️ Fiber analysis (renamed Fiber Edit in 0.3.12):**
  * *✨ New*:
    * Editing: E toggles edit mode, then N adds a filament, B deletes the selected ones and M joins
      them. New buttons "Join Selected", "Normalize to pixel size" and "Resample to 25 A spacing".
      Saving offers CSV or Amira.
  * *🔧 Changed*:
    * Adding instance points no longer switches to the 3D view.
  * *🐛 Bugfixes*:
    * Adding a filament to an empty point layer.
* **🔮 Prediction:**
  * *🐛 Bugfixes*:
    * Predict Microtubules TIRF failed when a file was picked (since 0.3.9).
* **🏋️ Training:**
  * *🐛 Bugfixes*:
    * "Export command" left out the kernel size.

</details>

<details>
    <summary><b>0.3.9 (2024-11-07)</b></summary>

* **📦 General:**
  * *🔧 Changed*:
    * Requires `tardis_em` 0.3.9 or newer. No other change from 0.3.8.

</details>

<details>
    <summary><b>0.3.8 (2024-11-07)</b></summary>

* **📦 General:**
  * *🔧 Changed*:
    * Requires `tardis_em` 0.3.8 or newer (was exactly 0.3.0).
* **✏️ Fiber analysis (renamed Fiber Edit in 0.3.12):**
  * *✨ New*:
    * "Select Image" lists the images in the folder and shows their saved masks and instances.
    * Options for pixel size, analysis channel, line thickness, `.nd2` frame, and
      "Save selected instance file". Results go to `Predictions/Analysis`.
  * *🔧 Changed*:
    * Prediction writes TIF and CSV files, then loads them back.

</details>

<details>
    <summary><b>0.3.1 (2024-09-11)</b></summary>

* **📦 General:**
  * *🔧 Changed*:
    * Requires exactly `tardis_em` 0.3.0 (was exactly 0.2.10). No code change.

</details>

<details>
    <summary><b>0.3.0 (2024-09-11)</b></summary>

* **📦 General:**
  * *🔧 Changed*:
    * Requires exactly `tardis_em` 0.2.10 with the `nd2` extra. The minimum PyTorch version is
      lowered to 2.2.2.
    * Instance points are coloured by instance ID, and adding results no longer hides other layers.
* **📂 Reader:**
  * *✨ New*:
    * Reader for `.mrc`, `.rec`, `.tif`, `.tiff` and `.nd2` images, and for TARDIS `.csv` instance
      files (as filament layers).
* **🔮 Prediction:**
  * *✨ New*:
    * "Predict Microtubules TIRF" widget.
* **✏️ Fiber analysis (renamed Fiber Edit in 0.3.12):**
  * *✨ New*:
    * "Fiber analysis" widget: runs the Actin, Microtubule or Microtubule_tirf workflow on a folder,
      analyses the filaments, and adds, removes or joins filaments.
* **🏋️ Training:**
  * *🐛 Bugfixes*:
    * The validation score used only the last batch. Validation now runs in evaluation mode.

</details>

<details>
    <summary><b>0.2.11 (2024-07-24)</b></summary>

* **🔮 Prediction:**
  * *🔧 Changed*:
    * The default instance output is CSV (was none).
  * *🐛 Bugfixes*:
    * Predict Microtubules 3D recomputed instances when the CNN threshold changed, instead of the
      DIST threshold.

</details>

<details>
    <summary><b>0.2.10 (2024-07-24)</b></summary>

* **🏋️ Training:**
  * *✨ New*:
    * "Export command for high-throughput" prints a `tardis_cnn_train` command.
* **🔮 Prediction:**
  * *🐛 Bugfixes*:
    * The export button in the prediction widgets was not connected.
    * The command exported by Predict TARDIS CNN used the mask flag in place of the pixel size.

</details>

<details>
    <summary><b>0.2.9 (2024-07-24)</b></summary>

* **📦 General:**
  * *✨ New*:
    * A file picker for checkpoints.
  * *🔧 Changed*:
    * Requires `tardis_em` 0.2.9 or newer.
* **🏋️ Training:**
  * *✨ New*:
    * "Correct Pixel Size [A]" field. Masks can be `.am`, `.CorrelationLines.am` or `.csv` files.
  * *🐛 Bugfixes*:
    * Training used the patch size as the pixel size.
* **🔮 Prediction:**
  * *✨ New*:
    * Predict TARDIS CNN: "Image type" (2D or 3D).
  * *🔧 Changed*:
    * Instances are recomputed as soon as the DIST threshold or a filter changes.
  * *🐛 Bugfixes*:
    * "Predict Membrane 2D" opened the empty Microtubules 2D module.
    * 2D results display correctly, and instance coordinates use Z, Y, X order.
    * Predict TARDIS CNN exported a `tardis_mt` command instead of `tardis_predict`.

</details>

<details>
    <summary><b>0.2.8 (2024-07-22)</b></summary>

First release on PyPI.

* **📦 General:**
  * *✨ New*:
    * Widgets: Train TARDIS CNN, Predict TARDIS CNN, Predict Microtubules 3D, Predict Membrane 2D
      and 3D, and Predict Actin 3D.
    * Requires Python 3.10, napari 0.5.0, `tardis_em` 0.2.8, PyTorch 2.3.0, NumPy 2.0.0 and PyQt5
      5.15.10, or newer.

</details>
