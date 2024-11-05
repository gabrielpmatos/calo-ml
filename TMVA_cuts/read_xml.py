import xml.etree.ElementTree as ET
import numpy as np
from tabulate import tabulate as tab



tree = ET.parse('/eos/home-t/tbenioff/VLL_Cut/build/mydataloader/weights/TMVAnalysis_CutsGA.weights.xml')
#root is the methods
root = tree.getroot()

# Find all <Bin> elements within <Weights>
bins = root.find('Weights').findall('Bin')
matrix = []
table = []
# Accessing attributes of each <Bin> node
for bin_node in bins:
    row = {'effS': [], 'effB': [], 'variables': []}
    ibin = bin_node.get('ibin')
    effS = bin_node.get('effS')
    effB = bin_node.get('effB')

    row['effS'] = round(float(effS), 3)
    row['effB'] = round(float(effB), 3)
    for cuts in bin_node.findall('Cuts'):
        for i in range(11): 
            cutMin = cuts.get('cutMin_' + str(i))
            if float(cutMin) < -10e10: 
                cutMin = '>'
            else: cutMin = round(float(cutMin),3)
            
            cutMax = cuts.get('cutMax_' + str(i))
            if float(cutMax) > 10e10: 
                cutMax = '<'
            else: 
                cutMax = round(float(cutMax),3)

            row['variables'].append(str(cutMin)+ str(cutMax))
    table.append(row)

#print(table)
restructured_table = [[row['effS'], row['effB']] + row['variables'] for row in table][::10]





headers = ["effS", "effB", "R_had", "f3",
                                  "R_eta", "w_eta2", "R_phi", 
                                  "w_stot", "w_s3", "f_side", 
                                  "dE_s", "E_ratio", "f1"]
print(tab(restructured_table, headers))
with open("cuts_table.txt", "w") as f:
    f.write(tab(restructured_table, headers=headers, tablefmt="plain"))
