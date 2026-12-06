"""Run continuous TES centers on AC, AP and CR with seed 2022."""

from run_officehome12_tes_div1p0 import ROOT, main


if __name__ == '__main__':
    configs = ROOT / 'configs-reproduce/exp-re/officehome/OPDA/tes_continuous'
    main(
        base_config=configs / 'officehome_AC_10-5-50_tes_continuous_seed2022.yaml',
        batch_dir=ROOT / 'output/officehome/tes_continuous_AC_AP_CR_seed2022',
        config_dir=configs,
        experiment_tag='continuous',
        tasks=('AC', 'AP', 'CR'),
        workdir=ROOT / 'output/officehome/tes_continuous_AC_AP_CR_seed2022/code',
    )
