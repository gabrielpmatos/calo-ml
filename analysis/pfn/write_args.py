### This code is outdated as I now submit one job which scans all hyperparameters at once ###

depths = ["3","6"]
widths = ["64", "128", "256"]
epochss = ["75"]
lrs = ["2e-4", "1e-3", "2e-4"]
bss = ["256", "512","1024"]
RLRpats = ["3","5"]
ESpats = ["5","10"]
RLRfacts = ["0.1","0.5"]
flag = "REPROCESSED"

with open('args.txt', 'a') as file:
    
    for depth in depths:
        for width in widths:
            for epochs in epochss:
                for lr in lrs:
                    for bs in bss:
                        for RLRpat in RLRpats:
                            for ESpat in ESpats:
                                for RLRfact in RLRfacts:
                                    file.write(f'/data/mbressan/lepton-jets/calo-ml/samples/cell-level/alp_e_60_GeV_{flag}.root:cells /data/mbressan/lepton-jets/calo-ml/samples/cell-level/gamma_e_60_GeV_{flag}.root:cells {depth} {width} {epochs} {lr} {bs} {RLRpat} {ESpat} {RLRfact} {flag}\n')
