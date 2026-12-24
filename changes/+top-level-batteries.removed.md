The seven battery names on the top-level `mushin` namespace (`mushin.classification_battery` and the rest), deprecated in 0.22, are removed.

  Migration: import `classification_battery`, `segmentation_battery` and `regression_battery` from `mushin.benchmark` (`from mushin.benchmark import classification_battery`). The other four batteries are removed there too: see the note on the detection, retrieval, image-quality and audio batteries.
