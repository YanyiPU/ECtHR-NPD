# ECtHR-NPD awards explorer

[Explore the published benchmark](https://yanyipu.github.io/ECtHR-NPD/) · [Research repository](https://github.com/YanyiPU/ECtHR-NPD) · [Data dictionary](https://github.com/YanyiPU/ECtHR-NPD/blob/d872781c28e10ab16a0d2c377e2eae63aee22d2f/DATA_DICTIONARY.md)

This branch serves a free, static research interface to the 14,575 judgments in the published case table. The source snapshot spans 27 June 1968 to 26 March 2026. Each observation represents one judgment. An application may have decisions at different stages. Amounts describe the benchmark labels in nominal euros. They do not establish payment or a legal entitlement.

Use the filters to choose years, Articles and respondent States. The breakdown view covers the court, the application, the type of violation, the award and economic context. Pin one selection to compare it with another. The Share view button copies the current link or saves a standalone HTML file. A saved file includes the entire embedded projection. CSV export contains group statistics for the active view.

## Source

Yanyi Pu, Damian A. Gonzalez-Salzberg, Zheng Yuan and Nikolaos Aletras. *How Much is a Human Right Worth? ECtHR-NPD: A Benchmark for Predicting Non-Pecuniary Damage Awards*. EMNLP 2026. Please cite the paper and identify [revision d872781c28](https://github.com/YanyiPU/ECtHR-NPD/tree/d872781c28e10ab16a0d2c377e2eae63aee22d2f).

The only input is [data/case_level.csv](https://github.com/YanyiPU/ECtHR-NPD/blob/d872781c28e10ab16a0d2c377e2eae63aee22d2f/data/case_level.csv) at Git blob `993c245b88ea615a242ee2974df286e0936f4243`. The explorer embeds selected case-level categories, year, recorded State, Article codes and monetary labels. It omits identifiers, the day and month of judgment, full text and applicant-level records. Sparse groups can remain identifiable. The page makes all calculations locally in the browser. It requires a modern browser with JavaScript and gzip decompression.

Source material © ECHR-CEDH. For research and education. Consult the [source terms](https://github.com/YanyiPU/ECtHR-NPD/blob/d872781c28e10ab16a0d2c377e2eae63aee22d2f/LICENSE_AND_SOURCE_TERMS.md) and [Court conditions](https://www.echr.coe.int/copyright-and-disclaimer). No additional licence is granted. The research dataset, code and paper documentation remain on the main branch.
