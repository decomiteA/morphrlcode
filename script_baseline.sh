#!/bin/bash 
source ../local_venv/bin/activate 
python train.py variant1_lowrange_d5_dt5_seed_1 --envname long_leg_ant --xmlfile variant_condition1 --timesteps 1_500_000_000
python train.py variant1_lowrange_d5_dt5_seed_2 --envname long_leg_ant --xmlfile variant_condition1 --timesteps 1_500_000_000
python train.py variant1_lowrange_d5_dt5_seed_3 --envname long_leg_ant --xmlfile variant_condition1 --timesteps 1_500_000_000
python train.py variant1_lowrange_d5_dt5_seed_4 --envname long_leg_ant --xmlfile variant_condition1 --timesteps 1_500_000_000
python train.py variant1_lowrange_d5_dt5_seed_5 --envname long_leg_ant --xmlfile variant_condition1 --timesteps 1_500_000_000
python train.py variant1_lowrange_d5_dt5_seed_6 --envname long_leg_ant --xmlfile variant_condition1 --timesteps 1_500_000_000
python train.py variant1_lowrange_d5_dt5_seed_7 --envname long_leg_ant --xmlfile variant_condition1 --timesteps 1_500_000_000
python train.py variant1_lowrange_d5_dt5_seed_8 --envname long_leg_ant --xmlfile variant_condition1 --timesteps 1_500_000_000

python train.py variant2_lowrange_d5_dt5_seed_1 --envname long_leg_ant --xmlfile variant_condition2 --timesteps 1_500_000_000
python train.py variant2_lowrange_d5_dt5_seed_2 --envname long_leg_ant --xmlfile variant_condition2 --timesteps 1_500_000_000
python train.py variant2_lowrange_d5_dt5_seed_3 --envname long_leg_ant --xmlfile variant_condition2 --timesteps 1_500_000_000
python train.py variant2_lowrange_d5_dt5_seed_4 --envname long_leg_ant --xmlfile variant_condition2 --timesteps 1_500_000_000
python train.py variant2_lowrange_d5_dt5_seed_5 --envname long_leg_ant --xmlfile variant_condition2 --timesteps 1_500_000_000
python train.py variant2_lowrange_d5_dt5_seed_6 --envname long_leg_ant --xmlfile variant_condition2 --timesteps 1_500_000_000
python train.py variant2_lowrange_d5_dt5_seed_7 --envname long_leg_ant --xmlfile variant_condition2 --timesteps 1_500_000_000
python train.py variant2_lowrange_d5_dt5_seed_8 --envname long_leg_ant --xmlfile variant_condition2 --timesteps 1_500_000_000


python train.py variant3_lowrange_d5_dt5_seed_1 --envname long_leg_ant --xmlfile variant_condition3 --timesteps 1_500_000_000
python train.py variant3_lowrange_d5_dt5_seed_2 --envname long_leg_ant --xmlfile variant_condition3 --timesteps 1_500_000_000
python train.py variant3_lowrange_d5_dt5_seed_3 --envname long_leg_ant --xmlfile variant_condition3 --timesteps 1_500_000_000
python train.py variant3_lowrange_d5_dt5_seed_4 --envname long_leg_ant --xmlfile variant_condition3 --timesteps 1_500_000_000
python train.py variant3_lowrange_d5_dt5_seed_5 --envname long_leg_ant --xmlfile variant_condition3 --timesteps 1_500_000_000
python train.py variant3_lowrange_d5_dt5_seed_6 --envname long_leg_ant --xmlfile variant_condition3 --timesteps 1_500_000_000
python train.py variant3_lowrange_d5_dt5_seed_7 --envname long_leg_ant --xmlfile variant_condition3 --timesteps 1_500_000_000
python train.py variant3_lowrange_d5_dt5_seed_8 --envname long_leg_ant --xmlfile variant_condition3 --timesteps 1_500_000_000


python train.py variant4_lowrange_d5_dt5_seed_1 --envname long_leg_ant --xmlfile variant_condition4 --timesteps 1_500_000_000
python train.py variant4_lowrange_d5_dt5_seed_2 --envname long_leg_ant --xmlfile variant_condition4 --timesteps 1_500_000_000
python train.py variant4_lowrange_d5_dt5_seed_3 --envname long_leg_ant --xmlfile variant_condition4 --timesteps 1_500_000_000
python train.py variant4_lowrange_d5_dt5_seed_4 --envname long_leg_ant --xmlfile variant_condition4 --timesteps 1_500_000_000
python train.py variant4_lowrange_d5_dt5_seed_5 --envname long_leg_ant --xmlfile variant_condition4 --timesteps 1_500_000_000
python train.py variant4_lowrange_d5_dt5_seed_6 --envname long_leg_ant --xmlfile variant_condition4 --timesteps 1_500_000_000
python train.py variant4_lowrange_d5_dt5_seed_7 --envname long_leg_ant --xmlfile variant_condition4 --timesteps 1_500_000_000
python train.py variant4_lowrange_d5_dt5_seed_8 --envname long_leg_ant --xmlfile variant_condition4 --timesteps 1_500_000_000



# python train.py baseline_lowrange_d5_dt5_short_seed_1 --envname long_leg_ant --xmlfile lower_leg_short --timesteps 1_500_000_000
# python train.py baseline_lowrange_d5_dt5_short_seed_2 --envname long_leg_ant --xmlfile lower_leg_short --timesteps 1_500_000_000
# python train.py baseline_lowrange_d5_dt5_short_seed_3 --envname long_leg_ant --xmlfile lower_leg_short --timesteps 1_500_000_000
# python train.py baseline_lowrange_d5_dt5_short_seed_4 --envname long_leg_ant --xmlfile lower_leg_short --timesteps 1_500_000_000
# python train.py baseline_lowrange_d5_dt5_short_seed_5 --envname long_leg_ant --xmlfile lower_leg_short --timesteps 1_500_000_000
# python train.py baseline_lowrange_d5_dt5_short_seed_6 --envname long_leg_ant --xmlfile lower_leg_short --timesteps 1_500_000_000
# python train.py baseline_lowrange_d5_dt5_short_seed_7 --envname long_leg_ant --xmlfile lower_leg_short --timesteps 1_500_000_000
# python train.py baseline_lowrange_d5_dt5_short_seed_8 --envname long_leg_ant --xmlfile lower_leg_short --timesteps 1_500_000_000

# python train.py baseline_lowrange_d5_dt5_mshort_seed_1 --envname long_leg_ant --xmlfile lower_leg_mshort --timesteps 1_500_000_000
# python train.py baseline_lowrange_d5_dt5_mshort_seed_2 --envname long_leg_ant --xmlfile lower_leg_mshort --timesteps 1_500_000_000
# python train.py baseline_lowrange_d5_dt5_mshort_seed_3 --envname long_leg_ant --xmlfile lower_leg_mshort --timesteps 1_500_000_000
# python train.py baseline_lowrange_d5_dt5_mshort_seed_4 --envname long_leg_ant --xmlfile lower_leg_mshort --timesteps 1_500_000_000
# python train.py baseline_lowrange_d5_dt5_mshort_seed_5 --envname long_leg_ant --xmlfile lower_leg_mshort --timesteps 1_500_000_000
# python train.py baseline_lowrange_d5_dt5_mshort_seed_6 --envname long_leg_ant --xmlfile lower_leg_mshort --timesteps 1_500_000_000
# python train.py baseline_lowrange_d5_dt5_mshort_seed_7 --envname long_leg_ant --xmlfile lower_leg_mshort --timesteps 1_500_000_000
# python train.py baseline_lowrange_d5_dt5_mshort_seed_8 --envname long_leg_ant --xmlfile lower_leg_mshort --timesteps 1_500_000_000


# python train.py baseline_lowrange_d5_dt5_seed_1 --envname long_leg_ant --xmlfile baseline --timesteps 1_500_000_000
# python train.py baseline_lowrange_d5_dt5_seed_2 --envname long_leg_ant --xmlfile baseline --timesteps 1_500_000_000
# python train.py baseline_lowrange_d5_dt5_seed_3 --envname long_leg_ant --xmlfile baseline --timesteps 1_500_000_000
# python train.py baseline_lowrange_d5_dt5_seed_4 --envname long_leg_ant --xmlfile baseline --timesteps 1_500_000_000
# python train.py baseline_lowrange_d5_dt5_seed_5 --envname long_leg_ant --xmlfile baseline --timesteps 1_500_000_000
# python train.py baseline_lowrange_d5_dt5_seed_6 --envname long_leg_ant --xmlfile baseline --timesteps 1_500_000_000
# python train.py baseline_lowrange_d5_dt5_seed_7 --envname long_leg_ant --xmlfile baseline --timesteps 1_500_000_000
# python train.py baseline_lowrange_d5_dt5_seed_8 --envname long_leg_ant --xmlfile baseline --timesteps 1_500_000_000

# python train.py upperleg_lowrange_d5_dt5_mlong_seed_1 --envname long_leg_ant --xmlfile upper_leg_mlong --timesteps 1_500_000_000
# python train.py upperleg_lowrange_d5_dt5_mlong_seed_2 --envname long_leg_ant --xmlfile upper_leg_mlong --timesteps 1_500_000_000
# python train.py upperleg_lowrange_d5_dt5_mlong_seed_3 --envname long_leg_ant --xmlfile upper_leg_mlong --timesteps 1_500_000_000
# python train.py upperleg_lowrange_d5_dt5_mlong_seed_4 --envname long_leg_ant --xmlfile upper_leg_mlong --timesteps 1_500_000_000
# python train.py upperleg_lowrange_d5_dt5_mlong_seed_5 --envname long_leg_ant --xmlfile upper_leg_mlong --timesteps 1_500_000_000
# python train.py upperleg_lowrange_d5_dt5_mlong_seed_6 --envname long_leg_ant --xmlfile upper_leg_mlong --timesteps 1_500_000_000
# python train.py upperleg_lowrange_d5_dt5_mlong_seed_7 --envname long_leg_ant --xmlfile upper_leg_mlong --timesteps 1_500_000_000
# python train.py upperleg_lowrange_d5_dt5_mlong_seed_8 --envname long_leg_ant --xmlfile upper_leg_mlong --timesteps 1_500_000_000

# python train.py upperleg_lowrange_d5_dt5_xlong_seed_1 --envname long_leg_ant --xmlfile upper_leg_xlong --timesteps 1_500_000_000
# python train.py upperleg_lowrange_d5_dt5_xlong_seed_2 --envname long_leg_ant --xmlfile upper_leg_xlong --timesteps 1_500_000_000
# python train.py upperleg_lowrange_d5_dt5_xlong_seed_3 --envname long_leg_ant --xmlfile upper_leg_xlong --timesteps 1_500_000_000
# python train.py upperleg_lowrange_d5_dt5_xlong_seed_4 --envname long_leg_ant --xmlfile upper_leg_xlong --timesteps 1_500_000_000
# python train.py upperleg_lowrange_d5_dt5_xlong_seed_5 --envname long_leg_ant --xmlfile upper_leg_xlong --timesteps 1_500_000_000
# python train.py upperleg_lowrange_d5_dt5_xlong_seed_6 --envname long_leg_ant --xmlfile upper_leg_xlong --timesteps 1_500_000_000
# python train.py upperleg_lowrange_d5_dt5_xlong_seed_7 --envname long_leg_ant --xmlfile upper_leg_xlong --timesteps 1_500_000_000
# python train.py upperleg_lowrange_d5_dt5_xlong_seed_8 --envname long_leg_ant --xmlfile upper_leg_xlong --timesteps 1_500_000_000
