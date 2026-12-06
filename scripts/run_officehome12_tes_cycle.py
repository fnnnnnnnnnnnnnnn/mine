"""Run all OfficeHome OPDA directions with cycle-selected unknown centers."""

from run_officehome12_tes_div1p0 import ROOT, main


if __name__ == '__main__':
    main(
        base_config=(ROOT / 'configs-reproduce/exp-re/officehome/OPDA/'
                     'officehome_CA_10-5-50_tes_resume_seed2022_cycle.yaml'),
        batch_dir=ROOT / 'output/officehome/tes_cycle_12domains_seed2022',
        config_dir=(ROOT / 'configs-reproduce/exp-re/officehome/OPDA/'
                    'tes_cycle_12domains'),
        experiment_tag='cycle',
    )
