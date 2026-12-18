# ECtHR-NPD awards explorer

[Explore the corrected outcomes](https://yanyipu.github.io/ECtHR-NPD/#trend=zero) · [Reproduce the original labels](https://yanyipu.github.io/ECtHR-NPD/#v=paper&trend=zero) · [Research repository](https://github.com/YanyiPU/ECtHR-NPD) · [Data dictionary](https://github.com/YanyiPU/ECtHR-NPD/blob/d872781c28e10ab16a0d2c377e2eae63aee22d2f/DATA_DICTIONARY.md)

This branch serves a free, static research interface to the 14,575 judgments in the published case table. The source snapshot spans 27 June 1968 to 26 March 2026. Each observation represents one judgment. An application may have decisions at different stages. The Court may award no compensation for non-pecuniary damage (NPD) even when it awards costs or pecuniary damages. The figures describe decisions. They cannot establish payment or an entitlement in a new case.

## Historical coverage and corrections

A zero award does not require currency conversion. Some positive awards in national currencies were excluded when a reliable euro amount could not be established. This can overrepresent zero outcomes in the early sample. The change around 1999 alone cannot establish a shift in the Court's practice. See [section 3.4 and Table 10 of the paper](https://aclanthology.org/2026.emnlp-main.1323.pdf#page=4).

On 18 December 2026 we corrected the outcomes for [Monaco v. Italy, point 2](https://hudoc.echr.coe.int/eng?i=001-57750) and [Styranowski v. Poland, point 2(a)](https://hudoc.echr.coe.int/eng?i=001-58264). The Court awarded ITL 5,000,000 and PLN 15,000 respectively. The original table recorded both as zero. In three further judgments the value in the euro column matched the amount in the original currency. We could not verify the conversion. The corrected view retains all five as positive outcomes and omits them from euro statistics.

| Sample | Judgments | Zero NPD | Positive NPD | Usable euro amounts in this view |
| --- | ---: | ---: | ---: | ---: |
| Corrected benchmark | 14,575 | 3,565 | 11,010 | 14,570 |
| Original paper labels | 14,575 | 3,567 | 11,008 | 14,575 |

The zero rate uses all known outcomes. Euro medians and means use only the amounts available in that view. Before 1999, 195 of 200 included judgments have a zero outcome after correction, compared with 197 in the original table. These checks are limited to specific rows. The historical exclusions remain.

The [correction table](corrections.csv) lists the five original amounts, source locations and published labels. Join it to the published case table by `case_id`. For a matching row, use `npd_awarded` for the binary outcome and leave `npd_amount_eur` missing. Do not fill these missing amounts with zero or the previous euro field. All other rows retain their published values. All five rows are in the training split. The paper's original files and reported scores remain unchanged.

## Using the explorer

Use the filters to choose years, Articles and respondent States. The breakdown view covers the court, the application, the type of violation, the award and economic context. Pin one selection to compare it with another. The Share view button copies the current link or saves a standalone HTML file. A saved file includes the entire embedded projection. CSV export contains group statistics for the active view.

## Source

Yanyi Pu, Damian A. Gonzalez-Salzberg, Zheng Yuan and Nikolaos Aletras. *How Much is a Human Right Worth? ECtHR-NPD: A Benchmark for Predicting Non-Pecuniary Damage Awards*. EMNLP 2026. Please cite the paper and identify [revision d872781c28](https://github.com/YanyiPU/ECtHR-NPD/tree/d872781c28e10ab16a0d2c377e2eae63aee22d2f).

The base table is [data/case_level.csv](https://github.com/YanyiPU/ECtHR-NPD/blob/d872781c28e10ab16a0d2c377e2eae63aee22d2f/data/case_level.csv) at Git blob `993c245b88ea615a242ee2974df286e0936f4243`. The explorer embeds selected case-level categories, year, recorded State, Article codes and amounts. The projected rows omit identifiers, the day and month of judgment, full text and applicant-level records. The correction note identifies the five source judgments for verification. Sparse groups can remain identifiable. The page makes all calculations locally in the browser. It requires a modern browser with JavaScript and gzip decompression.

Source material © ECHR-CEDH. For research and education. Consult the [source terms](https://github.com/YanyiPU/ECtHR-NPD/blob/d872781c28e10ab16a0d2c377e2eae63aee22d2f/LICENSE_AND_SOURCE_TERMS.md) and [Court conditions](https://www.echr.coe.int/copyright-and-disclaimer). No additional licence is granted. The research dataset, code and paper documentation remain on the main branch.
