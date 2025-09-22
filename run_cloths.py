import multiprocessing as mp
import subprocess
import os
import argparse

# Parse command-line arguments
parser = argparse.ArgumentParser(description="Run Warp simulations in parallel")
parser.add_argument("--num-frames", type=int, default=100, help="Number of frames per simulation")
args = parser.parse_args()
NUM_FRAMES = args.num_frames

# filtered_cloth_names = ['rand_05H6WP8PJX', 'rand_0DGH540E96', 'rand_0KIRQ2KQZJ', 'rand_0OSTSX60RA', 'rand_0RB48NAGMQ', 'rand_166TVX8TI3', 'rand_1KMN65OI4O', 'rand_1R0Z915QZV', 'rand_1VTJGQ86O0', 'rand_1Z4IMKM9ZT', 'rand_22I0Y5JF41', 'rand_2I6VFET8AY', 'rand_2M8H83CQJP', 'rand_2NAQR4I752', 'rand_2VXT84EGA1', 'rand_2XHO4MYZMQ', 'rand_2ZRIC1YOF9', 'rand_2ZZFSDFHM4', 'rand_314WIE6LW0', 'rand_36T7IK65B4', 'rand_3CELEO1YL4', 'rand_3K0MXD21SA', 'rand_3KMTQ4ACUF', 'rand_3KT4Q4TMFH', 'rand_3LW3GGSJD5', 'rand_3SO4WIR3E2', 'rand_4AFVVES4KY', 'rand_4HA65J35I0', 'rand_4IPL5PFBM7', 'rand_4NB51KJC65', 'rand_4ZM6Q1MTTJ', 'rand_502UI3ELOJ', 'rand_57NZEOIBHZ', 'rand_5BJA8OGKMN', 'rand_5HJO6RALMU', 'rand_5MWIJLRPVS', 'rand_6HOJ5E0QLT', 'rand_6IVUY27J83', 'rand_6U5A609SEB', 'rand_6UVBMJ5MUU', 'rand_71I4K8S021', 'rand_7H0SFJ3OZI', 'rand_7KLCX4UIO8', 'rand_7OUPQ20XGR', 'rand_7VHJKFAJQW', 'rand_85TVJLMFGP', 'rand_8FRBW85OVH', 'rand_8WLNCFL4I6', 'rand_8Y4D85ACW7', 'rand_9MUWO9L0J2', 'rand_9UW8INWFG0', 'rand_AUBL9BNUUC', 'rand_AZBYKKUGI8', 'rand_BJ42ENVMA5', 'rand_BP0FMHPISQ', 'rand_BZ4PA90D3P', 'rand_C1WYZBK90A', 'rand_C300F8WXY7', 'rand_C53T3CRBVD', 'rand_C6TLASLVXG', 'rand_C9WM8Y1FBS', 'rand_CAFATIJOUG', 'rand_CDK5IKZ58H', 'rand_CRC88ETMAO', 'rand_CTK2QSY7DJ', 'rand_CUTPFV9EJ1', 'rand_D7X0X7F0F2', 'rand_DG3L369ZLI', 'rand_DZVB9BOO30', 'rand_E3WEXAWXGJ', 'rand_E81HD69NNW', 'rand_EAGYAI6YAL', 'rand_EUQVO5PTST', 'rand_EXW372UN4L', 'rand_F3FLO44FAO', 'rand_F8M5O5MMT5', 'rand_F9OBBQTN06', 'rand_FJJ044I4UG', 'rand_FKQ1P11XVD', 'rand_FM64DAFLYP', 'rand_FXLCSDLAPV', 'rand_G4MT4KN9L7', 'rand_G9ZOGMVY3A', 'rand_GASYWQB78F', 'rand_GB8ZFNEE98', 'rand_GIJ02COAN9', 'rand_GKTDGOUG58', 'rand_GVL56PV1GQ', 'rand_H758EV0TMN', 'rand_HA3DD4QOW3', 'rand_HDDTX5BK74', 'rand_HHXGZ2RETZ', 'rand_HI7DJ0EV6H', 'rand_HM54VGNHWN', 'rand_I43DGUU4WY', 'rand_I7JLPNN8Z2', 'rand_I9SYQM08IK', 'rand_ILP01O238H', 'rand_J8QMPEHICF', 'rand_J8XU299K5B', 'rand_JDBMFWNBKJ', 'rand_JSKY5EAWOG', 'rand_JWP9DEPCEX', 'rand_K1KGDAH74Q', 'rand_K4YVUO220R', 'rand_K5CHHPWUSA', 'rand_K8CWDS74PS', 'rand_K9WTPAA26X', 'rand_KC2MKTIOVP', 'rand_KJBWIIHIBI', 'rand_KLX8NWAG66', 'rand_KZGGEOC07O', 'rand_L2AMTAHE4A', 'rand_LKC1OG530J', 'rand_LU5F3Q4E7K', 'rand_LX6S3O6EEC', 'rand_LZ5FYHNNNE', 'rand_LZMP08913H', 'rand_M88HWC8EJT', 'rand_MPMLNGI49K', 'rand_MZ04PH07QA', 'rand_N4AB8GAWMF', 'rand_N4ABCA3VMS', 'rand_NDPXFT23L2', 'rand_NF31FYNRTZ', 'rand_NHPQYZRSSI', 'rand_NHV90PKX20', 'rand_NJRP2DLW5B', 'rand_NSFQ1KPQ93', 'rand_NZ9PECLPED', 'rand_O6OD53HXL2', 'rand_O9FI1BXE6E', 'rand_OCKB0V1X2Y', 'rand_OCYJ9TEWHX', 'rand_OIXFIIRJLF', 'rand_P15SZ7TIM0', 'rand_P9CM7RF9M5', 'rand_PCLIIBCZBY', 'rand_PIB2FP8WA9', 'rand_PM7T1NWM55', 'rand_PMCAPOL0OB', 'rand_Q3032XYCKQ', 'rand_Q4OXVMVK97', 'rand_RS95QBNS71', 'rand_RVLLKAK08U', 'rand_SHW66G2GVE', 'rand_SK02QFEQA8', 'rand_SK6U9B4V65', 'rand_SLOVEP7RCA', 'rand_ST12KJGAUF', 'rand_TB8SD4KILV', 'rand_TMBCDOCSYR', 'rand_TMNRWEEEG9', 'rand_TN1PDCXQO3', 'rand_TRUD819TCZ', 'rand_TW0634G7I4', 'rand_U32UJ1FZ0S', 'rand_UKP12M48AO', 'rand_V5V7VRWFN2', 'rand_V7F8J43Q5G', 'rand_VC9MXP6AFQ', 'rand_VHGQUHX9Z5', 'rand_VW8W0AEED1', 'rand_WGNZBPP7M3', 'rand_WHK1QOIH0Y', 'rand_WL5Q8YBDXQ', 'rand_WO63D947JG', 'rand_X12H8BGG4Y', 'rand_X2SWPTO9L9', 'rand_X3P2V1MYBX', 'rand_X562PZRL91', 'rand_XBCIPUQV8D', 'rand_XDKRLUC95Z', 'rand_XLOR2W206Y', 'rand_XTBGAYULF8', 'rand_XWKNLIIEFS', 'rand_Y03LPZ367Z', 'rand_Y7DZE6A4IU', 'rand_YEXSJ41N6E', 'rand_Z1UHNZRTYL', 'rand_ZJB6D0GV56', 'rand_ZLDNCUM0GY', 'rand_ZMTKIFIKID', 'rand_ZT1EALL22U', 'rand_ZY50R49CHY']

# data set /1
filtered_cloth_names = ['rand_00MP0SPHA4', 'rand_02HUVIVTBC', 'rand_03VA7ZYYHZ', 'rand_041L4IHB7W', 'rand_0D3KM0Z6ZA', 'rand_0LB0U8AY1Y', 'rand_0MBKM6ZVHD', 'rand_0Y6ZX6O97M', 'rand_1F9X18XIIW', 'rand_1GN0K5NA2V', 'rand_1Z61HPGUDS', 'rand_257XLAF482', 'rand_28R28NJ9TT', 'rand_2AIUX71P0X', 'rand_2NCWQSDFIY', 'rand_2U6DO0WOU4', 'rand_2VYGRSMXHI', 'rand_35PE3XXQ41', 'rand_3DG3WI18J0', 'rand_3GFBE21ZKW', 'rand_3OQ42O7CMC', 'rand_3QTMRDLDFC', 'rand_3RW557JIDN', 'rand_3UPF6999CY', 'rand_3VDHQTT7CP', 'rand_45AD7EWMGP', 'rand_472P3XCI9V', 'rand_4HPRKGJ0ED', 'rand_4RAH4H23XW', 'rand_4T2FWSOAUY', 'rand_4TPJLOUA2S', 'rand_52HWDMP88Q', 'rand_58RQKSYY6R', 'rand_5P3B6RED6L', 'rand_5WE9A84WGI', 'rand_63Y57RO1JI', 'rand_6974LSKT0X', 'rand_6J364J6Q1U', 'rand_6JE5ISBRWU', 'rand_6R6B2J5OEF', 'rand_6RNYN22TGX', 'rand_707P8KH3RP', 'rand_79Y0EECIBY', 'rand_7ES0DM8KXT', 'rand_7JEGL50KZD', 'rand_7SE80DU6ZA', 'rand_8C2RN1Z6C9', 'rand_8QODCVCMT7', 'rand_8RIJOUWTG1', 'rand_8WWC6X527C', 'rand_940XB43OZ1', 'rand_94X4FWM81Z', 'rand_9DCC3AG231', 'rand_9KD97VOWAM', 'rand_A5TCB8W0D3', 'rand_A5WHURJ5F8', 'rand_A9B1Y2PB58', 'rand_AD6O8KXJB8', 'rand_AFH10QG9Y8', 'rand_AG06C952DB', 'rand_AHJVHH4392', 'rand_B3FZYO072Y', 'rand_B64S5OYT42', 'rand_BFNTXLRXAK', 'rand_BH8TD9UP95', 'rand_BIFM6L6QFR', 'rand_BW0C702IYP', 'rand_C12MEZJGFM', 'rand_C3GPPKSOKV', 'rand_C5BJ6QRDB0', 'rand_C7THOBBH3X', 'rand_CFG15K84WB', 'rand_D8O3V8VUQD', 'rand_D8TV9SABOY', 'rand_DDC26C6JMO', 'rand_E6DNTZ5NMH', 'rand_ED395J71AM', 'rand_EOHPTOIN8N', 'rand_EWBFTPH8DT', 'rand_F0BLQDF8HW', 'rand_F1M4Y57SVO', 'rand_F2IRZHCRW5', 'rand_FE8IJXWNL6', 'rand_FNSBJ1SDY2', 'rand_FOOJ1C9YJM', 'rand_FQ0NQNO68O', 'rand_GAZWZC728H', 'rand_GIAVBI2EQC', 'rand_GYYFB0YGKC', 'rand_H35YX7ZRIK', 'rand_H3IX6CI72M', 'rand_H76DXMABBG', 'rand_HJCMK9J9YB', 'rand_HQAOTKGJN4', 'rand_HTWC3YBD4Z', 'rand_HZ39VIEISA', 'rand_IAVSTXF47Z', 'rand_IECJGJPB4D', 'rand_ILXPGJXFLV', 'rand_IZEZT0UN24', 'rand_JDHD83Q2EH', 'rand_JIX8HCZY0D', 'rand_KD6GJEQC41', 'rand_KK1DHF65JS', 'rand_KLMRNCWKVN', 'rand_KUSPT5A2AD', 'rand_L91CTHL2DI', 'rand_L9GX1XVCUL', 'rand_LO0VPP61R6', 'rand_LQR3XLBMHH', 'rand_LREQ35ST4E', 'rand_LYAZWFWQRK', 'rand_LZ6O9IVWJI', 'rand_MQ2TQVL18S', 'rand_MS67S0PTZS', 'rand_N3C91YHGWB', 'rand_N73R95VMXK', 'rand_NGYN66UEVZ', 'rand_NIVSN4DWDN', 'rand_O3B8A0PXH8', 'rand_O7FNUDXPAD', 'rand_O9A5TBBN32', 'rand_OCD4S70DQ0', 'rand_ONE2S6O8N3', 'rand_OYDWHJK5JG', 'rand_PC5C3KGZZ7', 'rand_PEFC71PQDF', 'rand_PW8K8EVLD3', 'rand_PWZU3O3A8E', 'rand_Q0NG4NXROV', 'rand_Q3BDSUCNFD', 'rand_Q3T78WWVBI', 'rand_QE7IEM9QX9', 'rand_QZ38XCH35V', 'rand_R74TENW3ML', 'rand_R7IRYDV2TX', 'rand_R7UK7GG1XX', 'rand_RFMX0TFWKL', 'rand_RUU19CMHKT', 'rand_RWAMVKCU5P', 'rand_RY0Z4Q233Y', 'rand_S0HNQS40QX', 'rand_S28B0RSRHL', 'rand_S5GYGPS6IO', 'rand_S9813Y4P5C', 'rand_SN16IMB8R3', 'rand_SOULIA0U8J', 'rand_T1N86XKSTW', 'rand_T4XRRLHWZN', 'rand_T5CE7E208U', 'rand_T61RUMQLV5', 'rand_TBFAFQ4KQZ', 'rand_TD68JI8XU6', 'rand_TQV49N3A2S', 'rand_TUE4JZ0LBB', 'rand_U4Y7W7I9G7', 'rand_UFU4TYK6XP', 'rand_UO71H0TWCD', 'rand_UQVRLPAFY8', 'rand_UYMYZ515TD', 'rand_V0T7Q1DOH1', 'rand_V5W0XGZXWP', 'rand_V6FMVRQ4W7', 'rand_VL2D4WNZQ6', 'rand_VML9O35DYR', 'rand_VT53CENXSM', 'rand_VY9NDF9PFU', 'rand_W010C3HUQE', 'rand_W77A749UAF', 'rand_WHT1OBOWZE', 'rand_WL0AUX7HV5', 'rand_X2Q9BP53FQ', 'rand_X2QRIDNBO9', 'rand_X7WXLLGDQ2', 'rand_XJYIZ4X244', 'rand_XQKN4WBCSD', 'rand_XZOMTM6TBJ', 'rand_Y8G6KT8PDA', 'rand_YOQWY4RZP8', 'rand_YQV0N3PWI6', 'rand_YT2P4VY7SQ', 'rand_YU4WGKTMF8', 'rand_ZAWMWPRNZ6', 'rand_ZH77B4LAMU', 'rand_ZIPP5BU7O0', 'rand_ZKFIWP023W', 'rand_ZLTDMPDPJK', 'rand_ZMYMLUWJK1', 'rand_ZYQ71SZ60N']

succesful_indices = [2,3, 12, 22, 52, 64, 65, 74, 80, 83, 86, 97, 98, 100]

# indices = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
# indices = [11, 12, 13, 14, 15, 16, 17, 18, 19, 20]

# indices = list(range(101, 183))

#doesnt actually have shirt we want
bad_indices = [183]

# indices = [13,14, 15, 16, 18, 20, 23, 28, 29, 31]
# indices = [182, 178, 181, 177, 176, 175, 172, 171, 170]

indices = list(range(0, 189))

#pseudo-successful
# basically folding is done, but at some point the cloth gets "stuck" to the gripper

#failed top-to-bottom
#at some point the gripper lets go of the cloth top/bottom keypoints too early

scripts = [
    f"uv run newton/examples/example_robot_manipulating_cloth_heuristic.py --num-frames {NUM_FRAMES} --viewer usd --stage-path example_robot_manipulating_cloth_heuristic_ds1_{idx}.usd --cloth-name {filtered_cloth_names[idx]} --device {'cuda:0' if i % 2 == 0 else 'cuda:1'}"
    for i, idx in enumerate(indices)
]

# Build scripts with dynamic --num-frames
# scripts = [
#     f"uv run newton/examples/example_robot_manipulating_cloth_heuristic.py --num-frames {NUM_FRAMES} --viewer usd --stage-path example_robot_manipulating_cloth_heuristic{indices[0]}.usd --cloth-name {filtered_cloth_names[indices[0]]} --device cuda:0",
#     f"uv run newton/examples/example_robot_manipulating_cloth_heuristic.py --num-frames {NUM_FRAMES} --viewer usd --stage-path example_robot_manipulating_cloth_heuristic{indices[1]}.usd --cloth-name {filtered_cloth_names[indices[1]]} --device cuda:0",
#     f"uv run newton/examples/example_robot_manipulating_cloth_heuristic.py --num-frames {NUM_FRAMES} --viewer usd --stage-path example_robot_manipulating_cloth_heuristic{indices[2]}.usd --cloth-name {filtered_cloth_names[indices[2]]} --device cuda:0",
#     f"uv run newton/examples/example_robot_manipulating_cloth_heuristic.py --num-frames {NUM_FRAMES} --viewer usd --stage-path example_robot_manipulating_cloth_heuristic{indices[3]}.usd --cloth-name {filtered_cloth_names[indices[3]]} --device cuda:0",
#     f"uv run newton/examples/example_robot_manipulating_cloth_heuristic.py --num-frames {NUM_FRAMES} --viewer usd --stage-path example_robot_manipulating_cloth_heuristic{indices[4]}.usd --cloth-name {filtered_cloth_names[indices[4]]} --device cuda:0",
#     f"uv run newton/examples/example_robot_manipulating_cloth_heuristic.py --num-frames {NUM_FRAMES} --viewer usd --stage-path example_robot_manipulating_cloth_heuristic{indices[5]}.usd --cloth-name {filtered_cloth_names[indices[5]]} --device cuda:1",
#     f"uv run newton/examples/example_robot_manipulating_cloth_heuristic.py --num-frames {NUM_FRAMES} --viewer usd --stage-path example_robot_manipulating_cloth_heuristic{indices[6]}.usd --cloth-name {filtered_cloth_names[indices[6]]} --device cuda:1",
#     f"uv run newton/examples/example_robot_manipulating_cloth_heuristic.py --num-frames {NUM_FRAMES} --viewer usd --stage-path example_robot_manipulating_cloth_heuristic{indices[7]}.usd --cloth-name {filtered_cloth_names[indices[7]]} --device cuda:1",
#     f"uv run newton/examples/example_robot_manipulating_cloth_heuristic.py --num-frames {NUM_FRAMES} --viewer usd --stage-path example_robot_manipulating_cloth_heuristic{indices[8]}.usd --cloth-name {filtered_cloth_names[indices[8]]} --device cuda:1",
#     f"uv run newton/examples/example_robot_manipulating_cloth_heuristic.py --num-frames {NUM_FRAMES} --viewer usd --stage-path example_robot_manipulating_cloth_heuristic{indices[9]}.usd --cloth-name {filtered_cloth_names[indices[9]]} --device cuda:1",
# ]

os.makedirs("logs", exist_ok=True)

def run_job(args):
    idx, cmd = args
    log_file = f"logs/job_{idx+1}.out"
    with open(log_file, "w") as f:
        proc = subprocess.Popen(
            cmd, shell=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1
        )
        for line in proc.stdout:
            tag = f"[JOB {idx+1}] "
            print(tag + line, end="")   # live stream
            f.write(line)
        proc.wait()
    return log_file

if __name__ == "__main__":
    with mp.Pool(processes=8) as pool:
        log_files = pool.map(run_job, list(enumerate(scripts)))

    print("All jobs finished.")
