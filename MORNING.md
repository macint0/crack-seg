# Morning report - Thu 03 Dec 23:22

## Jobs
- **done:** baseline, a_resnet34, b_dicebce, ctrl_r34_random, b_focaldice, ctrl_noaug, c_synth, c_synth_noaug, sam3_crack, sam3_ens, low25, low25_synth, low10, low10_synth, synth_only, low10_synthpre, pre_flatten, pre_median, pre_bilateral, pre_clahe, pre_all, b_dicebce_s1, b_dicebce_s2, c_synth_s1, c_synth_s2, c_synthv2_s0, c_synthv2_s1, c_synthv2_s2, mixer_smoke, mixercseg, mixer_smoke_k, baseline_s1, baseline_s2, ctrl_r34_random_s1, ctrl_r34_random_s2, a_resnet34_s1, a_resnet34_s2, low25_s1, low25_synth_s1, low10_s1, low10_synth_s1, low25_s2, low25_synth_s2, low10_s2, low10_synth_s2, gp_s0, gp_s0_apply, gp_s1, gp_s1_apply, gp_s2, gp_s2_apply, wrapup, wrapup2
- **failed:** none
- **still queued / running:** none

## Deep / zero-shot runs (F1 @ val threshold, 2 px tol.)

| run | val ODS | Crack500 | DeepCrack | CFD |
|---|---|---|---|---|
| a_resnet34 | 0.869 | 0.810 | 0.882 | 0.803 |
| a_resnet34_s1 | 0.871 | 0.815 | 0.911 | 0.781 |
| a_resnet34_s2 | 0.869 | 0.805 | 0.911 | 0.791 |
| b_dicebce | 0.863 | 0.811 | 0.886 | 0.804 |
| b_dicebce_s1 | 0.865 | 0.814 | 0.901 | 0.809 |
| b_dicebce_s2 | 0.866 | 0.814 | 0.894 | 0.818 |
| b_focaldice | 0.867 | 0.817 | 0.893 | 0.829 |
| baseline | 0.852 | 0.802 | 0.773 | 0.702 |
| baseline_s1 | 0.855 | 0.803 | 0.837 | 0.713 |
| baseline_s2 | 0.854 | 0.802 | 0.819 | 0.712 |
| c_synth | 0.863 | 0.816 | 0.903 | 0.822 |
| c_synth_noaug | 0.861 | 0.803 | 0.810 | 0.620 |
| c_synth_s1 | 0.866 | 0.816 | 0.894 | 0.774 |
| c_synth_s2 | 0.867 | 0.814 | 0.894 | 0.822 |
| c_synthv2_s0 | 0.862 | 0.817 | 0.911 | 0.796 |
| c_synthv2_s1 | 0.866 | 0.818 | 0.866 | 0.823 |
| c_synthv2_s2 | 0.864 | 0.808 | 0.909 | 0.818 |
| ctrl_noaug | 0.861 | 0.802 | 0.891 | 0.677 |
| ctrl_r34_random | 0.859 | 0.812 | 0.882 | 0.702 |
| ctrl_r34_random_s1 | 0.858 | 0.807 | 0.879 | 0.704 |
| ctrl_r34_random_s2 | 0.858 | 0.811 | 0.890 | 0.691 |
| low10 | 0.850 | 0.800 | 0.872 | 0.654 |
| low10_s1 | 0.850 | 0.797 | 0.876 | 0.713 |
| low10_s2 | 0.850 | 0.801 | 0.882 | 0.715 |
| low10_synth | 0.850 | 0.807 | 0.879 | 0.755 |
| low10_synth_s1 | 0.849 | 0.801 | 0.884 | 0.745 |
| low10_synth_s2 | 0.852 | 0.800 | 0.857 | 0.789 |
| low10_synthpre | 0.849 | 0.802 | 0.830 | 0.763 |
| low25 | 0.859 | 0.809 | 0.897 | 0.782 |
| low25_s1 | 0.864 | 0.804 | 0.883 | 0.782 |
| low25_s2 | 0.861 | 0.805 | 0.887 | 0.818 |
| low25_synth | 0.861 | 0.814 | 0.876 | 0.749 |
| low25_synth_s1 | 0.864 | 0.811 | 0.863 | 0.812 |
| low25_synth_s2 | 0.857 | 0.806 | 0.876 | 0.827 |
| mixer_smoke | 0.184 | 0.079 | - | - |
| mixer_smoke_k | 0.184 | 0.079 | - | - |
| mixercseg | 0.841 | 0.791 | 0.864 | 0.632 |
| pre_all | 0.846 | 0.792 | 0.884 | 0.782 |
| pre_bilateral | 0.862 | 0.812 | 0.893 | 0.784 |
| pre_clahe | 0.856 | 0.807 | 0.884 | 0.735 |
| pre_flatten | 0.851 | 0.796 | 0.850 | 0.777 |
| pre_median | 0.865 | 0.812 | 0.887 | 0.808 |
| sam3_crack | - | 0.602 | 0.929 | 0.870 |
| sam3_ens | - | 0.604 | 0.930 | 0.865 |
| synth_only | 0.342 | 0.369 | 0.748 | 0.580 |


## DEAP genetic programming

| run | state | gen | train fit | val F1 | best tree |
|---|---|---|---|---|---|
| gp_s0 | done | 250/250 | 0.670 | 0.705 | `gauss1(sub(gauss2(open3(flat)), erode3(add(stretch(img), stretch(gauss2(gauss2(erode3(img)` |
| gp_s1 | done | 250/250 | 0.733 | 0.713 | `med5(close7(gauss1(gauss1(sub(flat, stretch(add(img, erode3(img))))))))` |
| gp_s2 | done | 250/250 | 0.675 | 0.671 | `sub(dilate3(clahe(img)), stretch(add(img, gauss2(img))))` |

## Unified eval table (src/evaluate.py; F1 / ODS)

| method | dataset | F1 | ODS | mIoU |
|---|---|---|---|---|
| sam3_crack | cfd | 0.870 | 0.897 | 0.719 |
| sam3_ens | cfd | 0.865 | 0.889 | 0.715 |
| b_focaldice | cfd | 0.829 | 0.829 | 0.703 |
| low25_synth_s2 | cfd | 0.827 | 0.838 | 0.715 |
| c_synthv2_s1 | cfd | 0.823 | 0.829 | 0.713 |
| c_synth_s2 | cfd | 0.822 | 0.832 | 0.707 |
| c_synth | cfd | 0.822 | 0.830 | 0.709 |
| c_synthv2_s2 | cfd | 0.818 | 0.833 | 0.711 |
| low25_s2 | cfd | 0.818 | 0.819 | 0.699 |
| b_dicebce_s2 | cfd | 0.818 | 0.818 | 0.703 |
| low25_synth_s1 | cfd | 0.812 | 0.831 | 0.709 |
| b_dicebce_s1 | cfd | 0.809 | 0.813 | 0.698 |
| pre_median | cfd | 0.808 | 0.814 | 0.691 |
| b_dicebce | cfd | 0.804 | 0.804 | 0.698 |
| a_resnet34 | cfd | 0.803 | 0.811 | 0.702 |
| c_synthv2_s0 | cfd | 0.796 | 0.832 | 0.692 |
| a_resnet34_s2 | cfd | 0.791 | 0.793 | 0.695 |
| low10_synth_s2 | cfd | 0.789 | 0.795 | 0.693 |
| pre_bilateral | cfd | 0.784 | 0.785 | 0.686 |
| low25_s1 | cfd | 0.782 | 0.787 | 0.678 |
| pre_all | cfd | 0.782 | 0.796 | 0.696 |
| low25 | cfd | 0.782 | 0.782 | 0.681 |
| a_resnet34_s1 | cfd | 0.781 | 0.802 | 0.695 |
| pre_flatten | cfd | 0.777 | 0.777 | 0.685 |
| c_synth_s1 | cfd | 0.774 | 0.799 | 0.689 |
| low10_synthpre | cfd | 0.763 | 0.781 | 0.663 |
| classical_blackhat_pre_clahe | cfd | 0.759 | 0.601 | 0.677 |
| low10_synth | cfd | 0.755 | 0.757 | 0.676 |
| low25_synth | cfd | 0.749 | 0.751 | 0.685 |
| low10_synth_s1 | cfd | 0.745 | 0.768 | 0.680 |
| classical_blackhat_pre_all | cfd | 0.743 | 0.611 | 0.678 |
| pre_clahe | cfd | 0.735 | 0.744 | 0.684 |
| low10_s2 | cfd | 0.715 | 0.733 | 0.645 |
| low10_s1 | cfd | 0.713 | 0.715 | 0.657 |
| baseline_s1 | cfd | 0.713 | 0.714 | 0.651 |
| baseline_s2 | cfd | 0.712 | 0.714 | 0.656 |
| ctrl_r34_random_s1 | cfd | 0.704 | 0.705 | 0.657 |
| baseline | cfd | 0.702 | 0.704 | 0.656 |
| ctrl_r34_random | cfd | 0.702 | 0.708 | 0.649 |
| classical_frangi_v2 | cfd | 0.697 | 0.703 | 0.662 |
| ctrl_r34_random_s2 | cfd | 0.691 | 0.693 | 0.652 |
| classical_frangi | cfd | 0.688 | 0.631 | 0.655 |
| classical_blackhat_pre_median | cfd | 0.685 | 0.603 | 0.657 |
| ctrl_noaug | cfd | 0.677 | 0.719 | 0.661 |
| low10 | cfd | 0.654 | 0.663 | 0.629 |
| mixercseg | cfd | 0.632 | 0.646 | 0.618 |
| classical_blackhat_pre_bilateral | cfd | 0.629 | 0.613 | 0.628 |
| classical_blackhat_pre_flatten_closing | cfd | 0.628 | 0.592 | 0.635 |
| classical_blackhat_pre_flatten | cfd | 0.624 | 0.593 | 0.633 |
| classical_blackhat | cfd | 0.623 | 0.599 | 0.633 |
| classical_blackhat_pre_none | cfd | 0.623 | 0.599 | 0.633 |
| c_synth_noaug | cfd | 0.620 | 0.634 | 0.644 |
| synth_only | cfd | 0.580 | 0.647 | 0.607 |
| classical_blackhat_v2 | cfd | 0.540 | 0.599 | 0.618 |
| gp_s1 | cfd | 0.365 | 0.386 | 0.522 |
| gp_s0 | cfd | 0.355 | 0.384 | 0.528 |
| gp_s2 | cfd | 0.229 | 0.425 | 0.505 |
| c_synthv2_s1 | crack500 | 0.818 | 0.819 | 0.784 |
| c_synthv2_s0 | crack500 | 0.817 | 0.817 | 0.783 |
| b_focaldice | crack500 | 0.817 | 0.817 | 0.783 |
| c_synth_s1 | crack500 | 0.816 | 0.816 | 0.782 |
| c_synth | crack500 | 0.816 | 0.816 | 0.782 |
| a_resnet34_s1 | crack500 | 0.815 | 0.815 | 0.782 |
| b_dicebce_s1 | crack500 | 0.814 | 0.815 | 0.782 |
| c_synth_s2 | crack500 | 0.814 | 0.814 | 0.781 |
| b_dicebce_s2 | crack500 | 0.814 | 0.815 | 0.781 |
| low25_synth | crack500 | 0.814 | 0.816 | 0.781 |
| ctrl_r34_random | crack500 | 0.812 | 0.813 | 0.780 |
| pre_bilateral | crack500 | 0.812 | 0.813 | 0.780 |
| pre_median | crack500 | 0.812 | 0.813 | 0.780 |
| low25_synth_s1 | crack500 | 0.811 | 0.812 | 0.779 |
| b_dicebce | crack500 | 0.811 | 0.811 | 0.779 |
| ctrl_r34_random_s2 | crack500 | 0.811 | 0.811 | 0.779 |
| a_resnet34 | crack500 | 0.810 | 0.810 | 0.778 |
| low25 | crack500 | 0.809 | 0.811 | 0.778 |
| c_synthv2_s2 | crack500 | 0.808 | 0.809 | 0.777 |
| pre_clahe | crack500 | 0.807 | 0.808 | 0.777 |
| low10_synth | crack500 | 0.807 | 0.808 | 0.775 |
| ctrl_r34_random_s1 | crack500 | 0.807 | 0.807 | 0.776 |
| low25_synth_s2 | crack500 | 0.806 | 0.807 | 0.775 |
| low25_s2 | crack500 | 0.805 | 0.805 | 0.775 |
| a_resnet34_s2 | crack500 | 0.805 | 0.805 | 0.776 |
| low25_s1 | crack500 | 0.804 | 0.805 | 0.774 |
| c_synth_noaug | crack500 | 0.803 | 0.803 | 0.774 |
| baseline_s1 | crack500 | 0.803 | 0.803 | 0.773 |
| ctrl_noaug | crack500 | 0.802 | 0.803 | 0.773 |
| low10_synthpre | crack500 | 0.802 | 0.804 | 0.772 |
| baseline_s2 | crack500 | 0.802 | 0.802 | 0.772 |
| baseline | crack500 | 0.802 | 0.802 | 0.773 |
| low10_synth_s1 | crack500 | 0.801 | 0.801 | 0.771 |
| low10_s2 | crack500 | 0.801 | 0.801 | 0.771 |
| low10 | crack500 | 0.800 | 0.801 | 0.771 |
| low10_synth_s2 | crack500 | 0.800 | 0.802 | 0.771 |
| low10_s1 | crack500 | 0.797 | 0.797 | 0.769 |
| pre_flatten | crack500 | 0.796 | 0.797 | 0.770 |
| pre_all | crack500 | 0.792 | 0.793 | 0.767 |
| mixercseg | crack500 | 0.791 | 0.792 | 0.765 |
| gp_s1 | crack500 | 0.665 | 0.665 | 0.687 |
| gp_s0 | crack500 | 0.653 | 0.655 | 0.677 |
| gp_s2 | crack500 | 0.632 | 0.558 | 0.621 |
| sam3_ens | crack500 | 0.604 | 0.685 | 0.659 |
| sam3_crack | crack500 | 0.602 | 0.703 | 0.658 |
| classical_blackhat_v2 | crack500 | 0.492 | 0.281 | 0.589 |
| classical_blackhat | crack500 | 0.396 | 0.296 | 0.555 |
| classical_blackhat_pre_none | crack500 | 0.396 | 0.296 | 0.555 |
| classical_blackhat_pre_median | crack500 | 0.396 | 0.298 | 0.556 |
| classical_blackhat_pre_clahe | crack500 | 0.379 | 0.234 | 0.545 |
| classical_blackhat_pre_bilateral | crack500 | 0.377 | 0.300 | 0.546 |
| synth_only | crack500 | 0.369 | 0.378 | 0.541 |
| classical_blackhat_pre_flatten_closing | crack500 | 0.325 | 0.247 | 0.533 |
| classical_blackhat_pre_flatten | crack500 | 0.266 | 0.204 | 0.516 |
| classical_blackhat_pre_all | crack500 | 0.251 | 0.176 | 0.509 |
| classical_frangi_v2 | crack500 | 0.216 | 0.174 | 0.509 |
| classical_frangi | crack500 | 0.128 | 0.137 | 0.472 |
| sam3_ens | deepcrack | 0.930 | 0.939 | 0.860 |
| sam3_crack | deepcrack | 0.929 | 0.939 | 0.860 |
| c_synthv2_s0 | deepcrack | 0.911 | 0.912 | 0.847 |
| a_resnet34_s2 | deepcrack | 0.911 | 0.911 | 0.839 |
| a_resnet34_s1 | deepcrack | 0.911 | 0.912 | 0.841 |
| c_synthv2_s2 | deepcrack | 0.909 | 0.917 | 0.846 |
| c_synth | deepcrack | 0.903 | 0.906 | 0.841 |
| b_dicebce_s1 | deepcrack | 0.901 | 0.902 | 0.836 |
| low25 | deepcrack | 0.897 | 0.901 | 0.822 |
| b_dicebce_s2 | deepcrack | 0.894 | 0.895 | 0.830 |
| c_synth_s2 | deepcrack | 0.894 | 0.903 | 0.836 |
| c_synth_s1 | deepcrack | 0.894 | 0.902 | 0.835 |
| pre_bilateral | deepcrack | 0.893 | 0.895 | 0.829 |
| b_focaldice | deepcrack | 0.893 | 0.894 | 0.827 |
| ctrl_noaug | deepcrack | 0.891 | 0.893 | 0.826 |
| ctrl_r34_random_s2 | deepcrack | 0.890 | 0.892 | 0.822 |
| low25_s2 | deepcrack | 0.887 | 0.888 | 0.820 |
| pre_median | deepcrack | 0.887 | 0.891 | 0.821 |
| b_dicebce | deepcrack | 0.886 | 0.887 | 0.823 |
| pre_clahe | deepcrack | 0.884 | 0.884 | 0.818 |
| low10_synth_s1 | deepcrack | 0.884 | 0.902 | 0.818 |
| pre_all | deepcrack | 0.884 | 0.884 | 0.817 |
| low25_s1 | deepcrack | 0.883 | 0.903 | 0.806 |
| a_resnet34 | deepcrack | 0.882 | 0.883 | 0.820 |
| low10_s2 | deepcrack | 0.882 | 0.891 | 0.806 |
| ctrl_r34_random | deepcrack | 0.882 | 0.885 | 0.816 |
| ctrl_r34_random_s1 | deepcrack | 0.879 | 0.883 | 0.816 |
| low10_synth | deepcrack | 0.879 | 0.893 | 0.815 |
| low25_synth_s2 | deepcrack | 0.876 | 0.884 | 0.819 |
| low25_synth | deepcrack | 0.876 | 0.889 | 0.818 |
| low10_s1 | deepcrack | 0.876 | 0.886 | 0.808 |
| low10 | deepcrack | 0.872 | 0.885 | 0.799 |
| c_synthv2_s1 | deepcrack | 0.866 | 0.894 | 0.814 |
| mixercseg | deepcrack | 0.864 | 0.866 | 0.800 |
| low25_synth_s1 | deepcrack | 0.863 | 0.894 | 0.805 |
| low10_synth_s2 | deepcrack | 0.857 | 0.897 | 0.802 |
| pre_flatten | deepcrack | 0.850 | 0.850 | 0.793 |
| baseline_s1 | deepcrack | 0.837 | 0.855 | 0.781 |
| low10_synthpre | deepcrack | 0.830 | 0.864 | 0.770 |
| baseline_s2 | deepcrack | 0.819 | 0.847 | 0.770 |
| c_synth_noaug | deepcrack | 0.810 | 0.870 | 0.771 |
| classical_blackhat_v2 | deepcrack | 0.789 | 0.704 | 0.759 |
| classical_blackhat | deepcrack | 0.789 | 0.774 | 0.748 |
| classical_blackhat_pre_none | deepcrack | 0.789 | 0.774 | 0.748 |
| classical_blackhat_pre_flatten_closing | deepcrack | 0.779 | 0.750 | 0.740 |
| classical_blackhat_pre_median | deepcrack | 0.774 | 0.803 | 0.739 |
| baseline | deepcrack | 0.773 | 0.797 | 0.742 |
| classical_blackhat_pre_bilateral | deepcrack | 0.771 | 0.802 | 0.741 |
| classical_blackhat_pre_clahe | deepcrack | 0.770 | 0.661 | 0.746 |
| classical_blackhat_pre_all | deepcrack | 0.767 | 0.666 | 0.740 |
| synth_only | deepcrack | 0.748 | 0.757 | 0.724 |
| classical_blackhat_pre_flatten | deepcrack | 0.748 | 0.683 | 0.718 |
| gp_s0 | deepcrack | 0.720 | 0.731 | 0.711 |
| classical_frangi_v2 | deepcrack | 0.686 | 0.729 | 0.673 |
| gp_s1 | deepcrack | 0.685 | 0.724 | 0.697 |
| classical_frangi | deepcrack | 0.652 | 0.585 | 0.636 |
| gp_s2 | deepcrack | 0.584 | 0.639 | 0.627 |

## Compute
- Colab: Current balance: 101.77 compute units | Usage rate: 0.00/hr

## Notes
- Colab reclaimed the first VM ~15 min after a test of mine disconnected its exec client; baseline restarted from scratch (~30 min T4 lost). Runner now keeps a client attached and mirrors last.pt every 10 min.
- Classical (tuned on Crack500 val) test F1, 2 px tol: black-hat Crack500 0.40 / DeepCrack 0.79 / CFD 0.62; Frangi 0.13 / 0.65 / 0.69. Preprocessing HURT classical on Crack500 val (0.27 with vs 0.40 without).
- Skeleton width estimates: median abs error 0.8 px (CFD), 2 px (DeepCrack), 13 px (Crack500: labels much wider than the dark crack core).
- SAM 3 (facebook/sam3, transformers) used instead of 3.1: the 3.1 release has no transformers weights and its update targets video tracking. CPU smoke test on 4 images: F1 0.92-0.96.
- Baseline U-Net (scratch, BCE) test F1 @ val threshold 0.41: Crack500 0.80 / DeepCrack 0.77 / CFD 0.70 (2 px tol). Note MixerCSeg's paper reports U-Net Crack500 F1 0.54 under a different split/protocol - see results/tables/mixercseg_reported.md.
- Classical pre ablation (black-hat, tuned w/o pre): CLAHE helps hairline CFD (F1 0.62 -> 0.76) and val (0.397 -> 0.406); median-41 flattening hurts Crack500 (0.40 -> 0.27; kernel ~ crack width so it removes the cracks themselves). Table: results/runs/classical_tuning/pre_ablation_blackhat.csv
- DEAP gp_s0 (evolved on Crack500 train, 250 gens): test F1 Crack500 0.65 / DeepCrack 0.72 / CFD 0.36 vs hand-designed black-hat 0.40 / 0.79 / 0.62 -> evolution specialises to Crack500's wide cracks and loses hairlines. Tree: gauss1(sub(gauss2(open3(flat)), erode3(add(stretch(img), stretch(gauss2(gauss2(erode3(img)))))))) .
- (a) a_resnet34 trained on an L4 (T4s were unavailable): 23 min, best val ODS 0.869 vs baseline 0.852.
- (b) b_dicebce: best val ODS 0.863 vs (a) 0.870 - Dice+BCE did not improve threshold-free val ODS on Crack500; check test F1 on thin-crack sets and b_focaldice.
- ctrl_r34_random (ResNet34-U-Net, no pretraining, BCE): best val ODS 0.859 -> architecture alone +0.007 over vanilla U-Net (0.852), ImageNet pretraining a further +0.011 (0.870).
- DEAP gp_s1: test F1 Crack500 0.67 / DeepCrack 0.69 / CFD 0.37 (seed 0: 0.65 / 0.72 / 0.36) - consistent across seeds. s1 tree: med5(close7(gauss1(gauss1(sub(flat, stretch(add(img, erode3(img)))))))) - same idea as s0 (flattened minus eroded/stretched copy).
- Ladder test F1 (C500/DeepCrack/CFD): baseline .802/.773/.702; r34 random .812/.882/.702; (a) .810/.882/.803; (b) dice+bce .811/.886/.804; focal+dice .817/.893/.829. Architecture drives DeepCrack (+.11), pretraining drives CFD hairlines (+.10), focal+dice best but margins small and single-seed.
- ctrl_noaug (b config, no standard augmentation): val ODS 0.861 vs 0.863 with aug; test F1 C500/DeepCrack/CFD 0.802/0.891/0.677 vs (b) .811/.886/.804.
- DEAP gp_s2: test F1 .632/.584/.229, tree sub(dilate3(clahe(img)), stretch(add(img, gauss2(img)))). Over 3 seeds: Crack500 0.65+-0.02 (stable), DeepCrack 0.66+-0.07, CFD 0.32+-0.08 (seed-dependent cross-dataset).
- (c) c_synth: val ODS 0.863 (= b) but test F1 C500 .816 (+.005), DeepCrack .903 (+.017), CFD .822 (+.018; ODS +.026) -> synthetic cracks improve cross-dataset generalisation, not in-domain fit. Single seed.
- Wide classical grid (v2, val-tuned): black-hat Crack500 F1 0.40 -> 0.49, DeepCrack 0.79 (=), CFD 0.62 -> 0.54 - tuning harder on Crack500 trades away hairlines (same as DEAP). Both v1 and v2 are in the table.
- Cause tags (auto): Crack500 shadow 303 / blur 169 / low_contrast 103 / hairline 7; DeepCrack shadow 74 / blur 36 / hairline 24; CFD hairline 108. Joint heuristic rewritten (was firing on 877 Crack500 images); it now finds no joints, so joint/stain tags need a manual pass.
- Incident 03:00: after c_synth, job execs hung (Colab CLI lost the execute request on a back-to-back reconnect; kernel idle ~25 min while the L4 billed ~1 CU). Fixed: 8 s pause before job exec, 3-min start check (kill + relaunch), 25-min no-progress check (kernel restart + resume from VM last.pt).
- 2x2 aug x synth (test F1 C500/DeepCrack/CFD): none .802/.891/.677; synth only .803/.810/.620; aug only .811/.886/.804; aug+synth .816/.903/.822. Synthetic cracks HURT cross-dataset without standard aug. Hypothesis: renderer v1 blurs + adds noise only in a band around the pasted crack -> shortcut cue ('locally re-blurred patch = crack'); global noise/blur aug masks it.
- Shortcut hypothesis for synth-without-aug NOT confirmed: high-freq energy beside the pasted crack is 1.11x (v1) vs 1.17x (v2 multiplier-only optics) - measurement also catches crack edges. Report the 2x2 result as observed; v2 renderer available via --synth-version 2.
- SAM 3 zero-shot ('crack'): test F1 Crack500 .602 (R .46; 322/1124 images with no instance at score>=0.5; ODS .703) / DeepCrack .929 (ODS .939) / CFD .870 (ODS .897). Beats every trained U-Net on both unseen datasets; fails on Crack500's textured asphalt, NOT on hairlines (opposite of the expectation) -> failure analysis should centre on texture, not width.
- Caveat for the report: SAM 3's training corpus is web-scale; public crack datasets (DeepCrack, CFD) may be in it, so 'zero-shot' = no fine-tuning by us, not guaranteed-unseen data.
- SAM 3 prompt ensemble ('crack','concrete crack','pavement crack'): F1 .604/.930/.865 vs single .602/.929/.870 - no gain; the SAME 322 Crack500 images get no instance under all 3 prompts -> a visual failure, not a wording one (good failure-case pool).
- Low-data 25%: test F1 C500/DeepCrack/CFD low25 .809/.897/.782 vs low25_synth .814/.876/.749 -> synth HURT cross-dataset at 25% (vs helped at 100%). Only the small in-domain gain (+.005) is consistent. Single-seed differences of +-.02-.03 (CFD has 118 images) may be noise -> synthetic benefit is NOT established yet.
- Low-data 10%: low10 .800/.872/.654 vs low10_synth .807/.879/.755 (CFD +.10). Synth effect on cross-dataset F1 across data levels: +.02 (100%), -.03 (25%), +.10 (10%) -> inconsistent with 1 seed; consistent: small in-domain gain (+.005-.007) and high CFD variance. Seed repeats needed.
- synth_only (3000 procedural renders, zero real images; best by real val at epoch 1, val ODS then falls as it overfits the render domain): test F1 C500 .369 / DeepCrack .748 / CFD .580 - close to the tuned classical chain (.40/.79/.62), far below real data. Quantifies the synthetic->real gap; background realism is the likely lever.
- low10_synthpre (pretrain on 3000 renders -> fine-tune on 10 % real): test F1 .802/.830/.763 vs low10 .800/.872/.654 and low10_synth .807/.879/.755 -> synthetic pretraining helps CFD hairlines (+.11) like online pasting, but costs DeepCrack (-.04).
- Stopped at 07:10 as asked. NOT run yet: the 5-run U-Net preprocessing ablation (pre_flatten/median/bilateral/clahe/all) - first in tonight's queue. Incident at the end: after the last job the runner lost track of the live L4 and kept requesting new VMs (refused); I unassigned the orphaned L4 manually (it billed ~10 min idle). Runner fix needed before tonight. Night 1 used ~21 CU (200 -> 179.2); L4s were needed after T4s ran out at 23:00.
- Runner fixed (1 Dec, daytime): liveness needs 2 consecutive successful listings without the session; before provisioning it clears the stale record and unassigns any VM it created that is still assigned; 'Aborted.' from colab new (name conflict) -> stop + retry. Helper: scripts/colab/assignments.py (list / unassign / cleanup).
- Decision 1 Dec: no Focal+Dice repeat of (c); Dice+BCE stays the ladder's loss (Focal+Dice reported as the alternative loss in (b)).
- Night 2 - pre_flatten (U-Net (b) + median-41 flattening): test F1 .796/.850/.777 vs (b) .811/.886/.804 -> flattening hurts the U-Net too, consistent with the classical ablation.
- Night 2 - pre_median (U-Net (b) + median 3x3 denoise): val ODS 0.865, test F1 0.812/0.887/0.808 vs (b) .811/.886/.804
- Night 2 - pre_bilateral (U-Net (b) + bilateral denoise): val ODS 0.862, test F1 0.812/0.893/0.784 vs (b) .811/.886/.804
- Night 2 - pre_clahe (U-Net (b) + CLAHE): val ODS 0.856, test F1 0.807/0.884/0.735 vs (b) .811/.886/.804
- CLAHE is the clearest classical-vs-learned contrast: classical black-hat CFD F1 .62 -> .76 with CLAHE, U-Net (b) CFD .804 -> .735 with CLAHE. Learned features already normalise contrast; CLAHE amplifies texture/noise and shifts the input distribution for unseen data.
- Night 2 - pre_all (flatten+median+CLAHE): val ODS 0.846, test F1 0.792/0.884/0.782. U-Net preprocessing ablation complete: no stage helps the U-Net; flattening and CLAHE hurt cross-dataset; median/bilateral neutral.
- Night 2 - b_dicebce_s1: val ODS 0.865, test F1 0.814/0.901/0.809 (seed 0: .811/.886/.804)
- Night 2 - b_dicebce_s2: val ODS 0.866, test F1 0.814/0.894/0.818
- Night 2 incident 04:22: c_synth_s1 killed (exit 137, out of RAM) - 6 dataloader workers each cache the train set (~1.3 GB) and a standard T4 VM has ~12.7 GB (night 1 ran these on an L4). Synth jobs switched to 3 workers; attempt 2 had already relaunched with 6 so it is expected to OOM again; attempt 3 uses 3 workers.
- 04:32: switched the remaining synthetic jobs from T4 to L4 (CPU-bound rendering: ~110 s/epoch on T4's 2 vCPU vs ~21 s on L4 - faster AND cheaper overall). c_synth_s1 resumes from its mirrored checkpoint (~epoch 7).
- 05:02: c_synth_s1 attempt 3 capped workers 6 -> 4 (14 GB VM) and resumed from epoch 14 - the OOM restarts lost little training. Remaining synthetic seeds run on the T4 (L4/G4 unavailable at 04:34), ETA ~midday; runner prefers L4 if it ever reprovisions.
- Night 2 - c_synth_s1: val ODS 0.866, test F1 0.816/0.894/0.774
- 06:57: remaining 4 synthetic runs moved to an L4 at a clean job boundary (T4 ran these at ~116 s/epoch). ETA ~08:45. MORNING.md is regenerated after they finish.
- 3-SEED VERDICT (renderer v1): test F1 mean+-std (b) vs (c): Crack500 .813+-.002 vs .815+-.001 (+.002); DeepCrack .894+-.008 vs .897+-.005 (+.003); CFD .810+-.007 vs .806+-.027 (-.004). No measurable effect - night-1's +.02 was seed luck (b seed 0 was its weakest seed). Only consistent signal: synthetic pasting makes CFD less stable across seeds. v2 renderer seeds pending.
- Stopped at ~08:00 Dec 2 at the user's request: c_synthv2_s0 interrupted mid-run (its last.pt is mirrored in checkpoints/ and resumes automatically), c_synthv2_s1/s2 not started. Rerun: wsl -d Ubuntu -- python3 scripts/colab/queue_runner.py queue/night2.txt --gpus L4,G4,T4 (finished jobs are skipped).
- Dec 2 daytime: night-2 finished (12/12). Resume hit 3 launcher snags (Git-Bash path rewrite, colab not on PATH outside a login shell, mirrored-checkpoint upload failed for an unlogged reason -> c_synthv2_s0 retrained from scratch). No L4/G4 free -> all 3 v2 runs on a T4 (~2.4 min/epoch, CPU-bound rendering), ~9 CU total; balance 154.96 CU. Fixes: train_unet re-selects best.pt when resuming without one; runner now logs chunk-upload/reassembly failures.
- Renderer v2 seeds: c_synthv2_s0 .817/.911/.796, s1 .818/.866/.823, s2 .808/.909/.818 (test F1 C500/DeepCrack/CFD).
- 3-SEED VERDICT (final; results/tables/seed_repeats.md). F1 at the Crack500-val threshold: no synth effect (b .813/.894/.810, v1 .815/.897/.806, v2 .814/.896/.812). Threshold-free ODS on the UNSEEN datasets does move: DeepCrack b .895+-.007 vs v1 .904+-.002 / v2 .908+-.012; CFD b .812+-.007 vs v1 .821+-.019 / v2 .831+-.002. Reading: synthetic cracks improve how the model ranks crack pixels out of domain (+.01-.02 ODS), but the threshold tuned on Crack500 val doesn't transfer (synth runs are higher-precision/lower-recall on CFD), so the gain disappears at a fixed threshold. n=3 seeds -> report as a consistent trend, not a significant result. v2 (no local noise band) is at least as good as v1, and the most stable on CFD ODS.
- Dec 3 night - MixerCSeg rerun on our split (benchmark item 9). Kernel: VMamba's selective-scan CUDA kernel would not build on Colab's 2026 image (pip build fails on py3.13; CUDA 13 removed cub::CTA_SYNC/cub::LaneId; torch headers need C++20). src/mixercseg_wrap.py now builds it in place with those 3 patches (exact equivalents). Check: 16-image smoke gives the same loss/val metrics as the pure-torch scan (0.54243 vs 0.54241, val ODS .1835 both) at ~80x the speed (14 s vs 1119 s).
- 02:47: full 50-epoch run on L4, ~17 min/epoch (755 s train + val) -> ETA ~16:00 Dec 3, ~33 CU. Val ODS by epoch: .796 .805 .816 .828 (epochs 0-3).
- Dec 3 13:04 - MixerCSeg 50-epoch run finished (VM stopped automatically, no VM assigned). Best val ODS .841 at epoch 14, then overfits (.820 by epoch 49). Test F1 (2 px, val thr .28): Crack500 .791 / DeepCrack .864 / CFD .632 vs U-Net (b) .813 / .894 / .810. Close to the paper's own Crack500 F1 (.776), so the reproduction is credible; under one protocol a tuned U-Net beats it and generalises much better. Details: results/tables/mixercseg_reported.md.
- Dec 3 afternoon - code-freeze prep done early: src/figures.py builds results/tables/headline.md + 6 figures in results/figures/ (headline F1, ladder, synth seeds, preprocessing, low-data, MixerCSeg val curve); comparison grids now show the 7 headline methods; README has a Results section. Reproducibility check: 'python -m src.evaluate --all' (16.5 min) re-scores all 43 methods from saved predictions and reproduces the committed table exactly (129 rows, 0.0 max diff); figures regenerate identically. --all now skips *smoke* runs.
- Dec 3 evening - "continue until tomorrow night". (1) Night-4 queue (queue/night4.txt, 14 jobs, L4) started 18:01: seeds 1/2 for the single-seed ladder steps (baseline, ctrl_r34_random, a_resnet34) and low-data +/- synth (10/25 %); est. ~10 h, ~30 CU. (2) New src/stats.py: paired bootstrap over test images (B=2000) for every comparison the report makes -> results/tables/significance.md; observed values reproduce results_table exactly. First read (seed-0 ladder): architecture -> DeepCrack +0.11 [+0.05,+0.18], pretraining -> CFD +0.10 [+0.07,+0.13], loss change n.s. everywhere; synth v2 ODS gain is significant on DeepCrack (+0.013 [+0.006,+0.021]) but NOT on CFD (+0.019 [-0.007,+0.047]: 118 images is too few to resolve 0.02); SAM 3 / MixerCSeg gaps vs U-Net all significant. (3) figures.py: ladder + low-data figures use mean +/- std automatically once every point has 3 seeds (seed 0 until then); ladder end-label overlap fixed.
- Dec 3 23:09 - night 4 finished: 14/14 done, 0 failed, all on one L4 (18:01-23:09, ~5 h, far under the 10 h estimate). Evaluated; tables, significance, figures, README regenerated. With 3 seeds: architecture -> DeepCrack +0.074 F1 [+0.038,+0.115] (seed 0 baseline was the unlucky one: 0.773 vs 0.837/0.819), pretraining -> CFD +0.093 [+0.061,+0.125], loss n.s. everywhere. Low data: synth at 10 % lifts CFD 0.694 -> 0.763 (+0.069 [+0.059,+0.079], positive for all 3 seeds); at 25 % no CFD effect and DeepCrack -0.017. Full-data synth: ODS gain significant on DeepCrack only. README findings rewritten accordingly.

## What I need from you tonight
- [ ] Nothing blocking. All training done (night 4 seed repeats included); tables, figures, significance tests and README are final - code freeze can be declared Dec 4. For slides/report: results/figures/*.png, results/tables/headline.md, results/tables/significance.md, results/cases/compare_<dataset>.png. Optional before Dec 6: hand-tag stain/joint cases in results/cases/tags_<dataset>.csv (manual_tags column).
