import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import preprocess
from pathlib import Path
import numpy as np
import awkward as ak
import uproot
import random
from constants import CELL_VARS, PARTICLE_VARS, DAUGHTER_VARS, CAL_VARS
from cluster import CalorimeterCluster

class Plotting:
    def __init__(self, file_path, tree = "physics"):
        path = Path(file_path)
        self.cells, self.parents, self.daughters, self.calo = preprocess._zip_events(path, tree)
        self.clusters = preprocess._make_cluster(self.cells, self.calo)


    #plotting indivual shower shapes ------------------------------------------------------------------------------
    def plot_f1(self, ax=None, bins = 50):
        if ax is None:
            fig, ax = plt.subplots()
        ax.hist(self.clusters.f1(), bins=bins, range=(min(self.clusters.f1()), max(self.clusters.f1())), histtype="step")
        ax.set_xlabel("f1")
        ax.set_ylabel("Events")
        ax.set_yscale('log')
        plt.xlim((min(self.clusters.f1()), max(self.clusters.f1())))

    def plot_f3(self, ax=None, bins = 50):
        if ax is None:
            fig, ax = plt.subplots()
        ax.hist(self.clusters.f3(), bins=bins, range=(min(self.clusters.f3()), max(self.clusters.f3())), histtype="step")
        ax.set_xlabel("f3")
        ax.set_ylabel("Events")
        ax.set_yscale('log')
        plt.xlim((min(self.clusters.f3()), max(self.clusters.f3())))

    def plot_E_ratio(self, ax=None, bins = 50):
        if ax is None:
            fig, ax = plt.subplots()
        ax.hist(self.clusters.E_ratio(), bins=bins, range=(0,1), histtype="step")
        ax.set_xlabel("E_ratio")
        ax.set_ylabel("Events")
        ax.set_yscale('log')
        plt.ylim((0,1))

    def plot_dE_s(self, ax=None, bins = 50):
        if ax is None:
            fig, ax = plt.subplots()
        ax.hist(self.clusters.dE_s(), bins=bins, range=(min(self.clusters.dE_s()), max(self.clusters.dE_s())), histtype="step")
        ax.set_xlabel("dE_s")
        ax.set_ylabel("Events")
        ax.set_yscale('log')
        plt.ylim((min(self.clusters.dE_s()), max(self.clusters.dE_s())))

    def plot_f_side(self, ax=None, bins = 50):
        if ax is None:
            fig, ax = plt.subplots()
        ax.hist(self.clusters.f_side(), bins=bins, range=(min(self.clusters.f_side()), max(self.clusters.f_side())), histtype="step")
        ax.set_xlabel("f_side")
        ax.set_ylabel("Events")
        ax.set_yscale('log')
        plt.ylim((min(self.clusters.f_side()), max(self.clusters.f_side())))

    def plot_w_stot(self, ax=None, bins = 50):
        if ax is None:
            fig, ax = plt.subplots()
        ax.hist(self.clusters.w_stot(), bins=bins, range=(min(self.clusters.w_stot()), max(self.clusters.w_stot())), histtype="step")
        ax.set_xlabel("w_stot")
        ax.set_ylabel("Events")
        ax.set_yscale('log')
        plt.ylim((min(self.clusters.w_stot()), max(self.clusters.w_stot())))

    def plot_w_s3(self, ax=None, bins = 50):
        if ax is None:
            fig, ax = plt.subplots()
        ax.hist(self.clusters.w_s3(), bins=bins, range=(min(self.clusters.w_s3()), max(self.clusters.w_s3())), histtype="step")
        ax.set_xlabel("w_s3")
        ax.set_ylabel("Events")
        ax.set_yscale('log')
        plt.ylim((min(self.clusters.w_s3()), max(self.clusters.w_s3())))

    def plot_w_eta2(self, ax=None, bins = 50):
        if ax is None:
            fig, ax = plt.subplots()
        ax.hist(self.clusters.w_eta2(), bins=bins, range=(min(self.clusters.w_eta2()), max(self.clusters.w_eta2())), histtype="step")
        ax.set_xlabel("w_eta2")
        ax.set_ylabel("Events")
        ax.set_yscale('log')
        plt.ylim((min(self.clusters.w_eta2()), max(self.clusters.w_eta2())))

    def plot_R_had1(self, ax=None, bins = 50):
        if ax is None:
            fig, ax = plt.subplots()
        ax.hist(self.clusters.R_had1(), bins=bins, range=(min(self.clusters.R_had1()), max(self.clusters.R_had1())), histtype="step")
        ax.set_xlabel("R_had1")
        ax.set_ylabel("Events")
        ax.set_yscale('log')
        plt.ylim((min(self.clusters.R_had1()), max(self.clusters.R_had1())))


    def plot_R_had(self, ax=None, bins = 50):
        if ax is None:
            fig, ax = plt.subplots()
        ax.hist(self.clusters.R_had(), bins=bins, range=(min(self.clusters.R_had()), max(self.clusters.R_had())), histtype="step")
        ax.set_xlabel("R_had")
        ax.set_ylabel("Events")
        ax.set_yscale('log')
        plt.ylim((min(self.clusters.R_had()), max(self.clusters.R_had())))

    def plot_R_eta(self, ax=None, bins = 50):    
        if ax is None:
            fig, ax = plt.subplots()
        ax.hist(self.clusters.R_eta(), bins=bins, range=(min(self.clusters.R_eta()), max(self.clusters.R_eta())), histtype="step")
        ax.set_xlabel("R_eta")
        ax.set_ylabel("Events")
        ax.set_yscale('log')
        plt.ylim((min(self.clusters.R_eta()), max(self.clusters.R_eta())))

    def plot_R_phi(self, ax=None, bins = 50):
        if ax is None:
            fig, ax = plt.subplots()
        ax.hist(self.clusters.R_phi(), bins=bins, range=(min(self.clusters.R_phi()), max(self.clusters.R_phi())), histtype="step")
        ax.set_xlabel("R_phi")
        ax.set_ylabel("Events")
        ax.set_yscale('log')
        plt.ylim((min(self.clusters.R_phi()), max(self.clusters.R_phi())))



    #plotting all shower shapes -------------------------------------------------------------------------------------
    def plot_shower_shapes(self, save_to_pdf = False, file = "shower_shapes.pdf"):
        fig, ax = plt.subplots(3, 4, figsize=(8.5, 11))

        self.plot_f1(ax[0,0])
        self.plot_f3(ax[0,1])
        self.plot_E_ratio(ax[0,2])
        self.plot_dE_s(ax[0,3])
        self.plot_f_side(ax[1,0])
        self.plot_w_stot(ax[1,1])
        self.plot_w_s3(ax[1,2])
        self.plot_w_eta2(ax[1,3])
        self.plot_R_had1(ax[2,0])
        self.plot_R_had(ax[2,1])
        self.plot_R_eta(ax[2,2])
        self.plot_R_phi(ax[2,3])

        plt.tight_layout()
        if save_to_pdf:
            plt.savefig(file)
        else:
            return fig



    #plotting parent information -----------------------------------------------------------------------

    def plot_particle_e(self, ax=None, bins = 50):
        if ax is None:
            fig, ax = plt.subplots()
        print(ak.flatten(self.parents.e))
        ax.hist(ak.flatten(self.parents.e), bins=bins, range=(min(ak.flatten(self.parents.e)), max(ak.flatten(self.parents.e))), histtype="step")
        ax.set_xlabel("Parent Energy (GeV)")
        ax.set_ylabel("Events")
        ax.set_yscale('log')
        plt.ylim(min(ak.flatten(self.parents.e)), max(ak.flatten(self.parents.e)))

    def plot_particle_px(self, ax=None, bins = 50):
        if ax is None:
            fig, ax = plt.subplots()
        ax.hist(self.parents.px, bins=bins, range=(min(ak.flatten(self.parents.px)), max(ak.flatten(self.parents.px))), histtype="step")
        ax.set_xlabel("Parent px")
        ax.set_ylabel("Events")
        ax.set_yscale('log')
        plt.ylim((min(ak.flatten(self.parents.px)), max(ak.flatten(self.parents.px))))
    
    def plot_particle_py(self, ax=None, bins = 50):
        if ax is None:
            fig, ax = plt.subplots()
        ax.hist(self.parents.py, bins=bins, range=(min(ak.flatten(self.parents.py)), max(ak.flatten(self.parents.py))), histtype="step")
        ax.set_xlabel("Parent py")
        ax.set_ylabel("Events")
        ax.set_yscale('log')
        plt.ylim((min(ak.flatten(self.parents.py)), max(ak.flatten(self.parents.py))))

    def plot_particle_pz(self, ax=None, bins = 50):
        if ax is None:
            fig, ax = plt.subplots()
        ax.hist(self.parents.pz, bins=bins, range=(min(ak.flatten(self.parents.pz)), max(ak.flatten(self.parents.pz))), histtype="step")
        ax.set_xlabel("Parent pz")
        ax.set_ylabel("Events")
        ax.set_yscale('log')
        plt.ylim((min(ak.flatten(self.parents.pz)), max(ak.flatten(self.parents.pz))))

    def plot_particle_pdgid(self, ax=None, bins = 50):
        if ax is None:
            fig, ax = plt.subplots()
        ax.hist(self.parents.pdgId, bins=3, range=(min(ak.flatten(self.parents.pdgId))-1, max(ak.flatten(self.parents.pdgId))+1), histtype="step")
        ax.set_xlabel("Parent pdgId")
        ax.set_ylabel("Events")
        ax.set_yscale('log')
        plt.ylim((min(ak.flatten(self.parents.pdgId))-1, max(ak.flatten(self.parents.pdgId))+1))



    #plotting all calo information -----------------------------------------------------------------------
        
    def plot_ECAL1_e(self, ax=None, bins = 50):
        if ax is None:
            fig, ax = plt.subplots()
        ax.hist(self.calo.ECAL1_e, bins=bins, range=(min((self.calo.ECAL1_e)), max((self.calo.ECAL1_e))), histtype="step")
        ax.set_xlabel("ECAL1 Energy (GeV)")
        ax.set_ylabel("Events")
        ax.set_yscale('log')
        plt.ylim((min((self.calo.ECAL1_e)), max((self.calo.ECAL1_e))))

    def plot_ECAL2_e(self, ax=None, bins = 50):
        if ax is None:
            fig, ax = plt.subplots()
        ax.hist(self.calo.ECAL2_e, bins=bins, range=(min((self.calo.ECAL2_e)), max((self.calo.ECAL2_e))), histtype="step")
        ax.set_xlabel("ECAL2 Energy (GeV)")
        ax.set_ylabel("Events")
        ax.set_yscale('log')
        plt.ylim(min((self.calo.ECAL2_e)), max((self.calo.ECAL2_e)))
                 
    def plot_ECAL3_e(self, ax=None, bins = 50):
        if ax is None:
            fig, ax = plt.subplots()
        ax.hist(self.calo.ECAL3_e, bins=bins, range=(min((self.calo.ECAL3_e)), max((self.calo.ECAL3_e))), histtype="step")
        ax.set_xlabel("ECAL3 Energy (GeV)")
        ax.set_ylabel("Events")
        ax.set_yscale('log')
        plt.ylim(min((self.calo.ECAL3_e)), max((self.calo.ECAL3_e)))
                 
    def plot_HCAL1_e(self, ax=None, bins = 50):
        if ax is None:
            fig, ax = plt.subplots()
        ax.hist(self.calo.HCAL1_e, bins=bins, range=(min((self.calo.HCAL1_e)), max((self.calo.HCAL1_e))), histtype="step")
        ax.set_xlabel("HCAL1 Energy (GeV)")
        ax.set_ylabel("Events")
        ax.set_yscale('log')
        plt.ylim(min((self.calo.HCAL1_e)), max((self.calo.HCAL1_e)))
                 
    def plot_HCAL2_e(self, ax=None, bins = 50): 
        if ax is None:
            fig, ax = plt.subplots()
        ax.hist(self.calo.HCAL2_e, bins=bins, range=(min((self.calo.HCAL2_e)), max((self.calo.HCAL2_e))), histtype="step")
        ax.set_xlabel("HCAL2 Energy (GeV)")
        ax.set_ylabel("Events")
        ax.set_yscale('log')
        plt.ylim(min((self.calo.HCAL2_e)), max((self.calo.HCAL2_e)))
                 
    def plot_HCAL3_e(self, ax=None, bins = 50):
        if ax is None:
            fig, ax = plt.subplots()
        ax.hist(self.calo.HCAL3_e, bins=bins, range=(min((self.calo.HCAL3_e)), max((self.calo.HCAL3_e))), histtype="step")
        ax.set_xlabel("HCAL3 Energy (GeV)")
        ax.set_ylabel("Events")
        ax.set_yscale('log')
        plt.ylim(min((self.calo.HCAL3_e)), max((self.calo.HCAL3_e)))
                 
    def plot_Calo_e(self, ax=None, bins = 50):
        if ax is None:
            fig, ax = plt.subplots()
        ax.hist(self.calo.Cal_e, bins=bins, range=(min((self.calo.Cal_e)), max((self.calo.Cal_e))), histtype="step")
        ax.set_xlabel("Calo Energy (GeV)")
        ax.set_ylabel("Events")
        ax.set_yscale('log')
        plt.ylim(min((self.calo.Cal_e)), max((self.calo.Cal_e)))
                 


    #plotting parent and calo together -----------------------------------------------------------------------  
    def plot_parent_calo(self, save_to_pdf = False, file = "parent_calo.pdf"):
        fig, ax = plt.subplots(3, 4, figsize=(8.5, 11))

        self.plot_particle_e(ax[0,0])
        self.plot_particle_px(ax[0,1])
        self.plot_particle_py(ax[0,2])
        self.plot_particle_pz(ax[0,3])
        self.plot_particle_pdgid(ax[1,0])
        self.plot_ECAL1_e(ax[1,1])
        self.plot_ECAL2_e(ax[1,2])
        self.plot_ECAL3_e(ax[1,3])
        self.plot_HCAL1_e(ax[2,0])
        self.plot_HCAL2_e(ax[2,1])
        self.plot_HCAL3_e(ax[2,2])
        self.plot_Calo_e(ax[2,3])

        plt.tight_layout()
        if save_to_pdf:
            plt.savefig(file)
        else:
            return fig

    #plotting cell information -----------------------------------------------------------------------
    def plot_cells_layer(self, save_to_pdf = False, file = "cells.pdf"):
        fig, ax = plt.subplots(6, 3, figsize=(8.5, 11))
        fig.tight_layout()

        layer_params = {
            "layer1" : {"data": self.cells[self.cells.l == 1], "x": 512, "y": 16, "e": 50, "ax":0},
            "layer2" : {"data": self.cells[self.cells.l == 2],"x": 64, "y": 64, "e": 50,  "ax":1},
            "layer3" : {"data": self.cells[self.cells.l == 3],"x": 32, "y": 64, "e": 50,  "ax":2},
            "layer4" : {"data": self.cells[self.cells.l == 4],"x": 16, "y": 16, "e": 50,  "ax":3},
            "layer5" : {"data": self.cells[self.cells.l == 5],"x": 16, "y": 16, "e": 50,  "ax":4},
            "layer6" : {"data": self.cells[self.cells.l == 6],"x": 8, "y": 8, "e": 50,  "ax":5},
        }

        # List of features to plot
        cell_features = [
            ("e", 0),
            ("x", 1),
            ("y", 2),
        ]

        for layer, params in layer_params.items():
            for feature, col in cell_features:
                data_values = ak.flatten(params["data"][feature])
                
                # Ensure data is not empty
                if len(data_values) == 0:
                    print(f"Warning: {feature} has no data.")
                    continue
                
                if feature == "e":
                    ax[params["ax"], col].hist(data_values, bins=params[feature], range=(min(data_values), max(data_values)), histtype="step")
                else:
                    ax[params["ax"], col].hist(data_values, bins=params[feature], range=(-1152,1152), histtype="step")
                ax[params["ax"], col].set_xlabel(layer + " " + feature)
                ax[params["ax"], col].set_ylabel("Events")
                ax[params["ax"], col].set_yscale('log')
                ax[params["ax"], col].set_ylim(bottom=0)

        if save_to_pdf:
            plt.savefig(file)
        else:
            return fig



    #plotting each layer -----------------------------------------------------------------------
                 
    def plot_layer1(self, event_number, ax=None, save_to_pdf = False, file = "layer1.pdf"):
        event = self.cells[event_number]
        layer1 = event[event.l == 1]

        min_x = min(layer1.x.to_numpy()) #- 2.25
        max_x = max(layer1.x.to_numpy()) #+ 2.25
        min_y = min(layer1.y.to_numpy()) #- 72
        max_y = max(layer1.y.to_numpy()) #+ 72

        x_bins = abs(max_x - min_x) / 4.5
        y_bins = abs(max_y - min_y) / 144
        if x_bins == 0: x_bins = 3
        if y_bins == 0: y_bins = 3

        if ax is None:
            fig, ax = plt.subplots()

        hist, xedges, yedges, im = ax.hist2d(layer1.x.to_numpy(), layer1.y.to_numpy(), bins=(int(x_bins), int(y_bins)), range=[[min_x, max_x], [min_y, max_y]], weights=layer1.e.to_numpy())
        ax.set_xlabel("layer 1 " + " x")
        ax.set_ylabel("y")
        cbar = plt.colorbar(im)
        cbar.set_label('Energy', rotation=270, labelpad=15)  


        if save_to_pdf:    
            plt.savefig(file)


    def plot_layer2(self, event_number, ax=None, save_to_pdf = False, file = "layer2.pdf"):
        event = self.cells[event_number]
        layer2 = event[event.l == 2]

        min_x = min(layer2.x.to_numpy()) #- 18
        max_x = max(layer2.x.to_numpy()) #+ 18
        min_y = min(layer2.y.to_numpy()) #- 18
        max_y = max(layer2.y.to_numpy()) #+ 18

        x_bins = abs(max_x - min_x) / 36
        y_bins = abs(max_y - min_y) / 36
        if x_bins == 0: x_bins = 3
        if y_bins == 0: y_bins = 3
        if ax is None:
            fig, ax = plt.subplots()

        hist, xedges, yedges, im = ax.hist2d(layer2.x.to_numpy(), layer2.y.to_numpy(), bins=(int(x_bins), int(y_bins)), range=[[min_x, max_x], [min_y, max_y]], weights=layer2.e.to_numpy())
        ax.set_xlabel("layer 2 " + " x")
        ax.set_ylabel("y")
        cbar = plt.colorbar(im)
        cbar.set_label('Energy', rotation=270, labelpad=15)  


        if save_to_pdf:    
            plt.savefig(file)



    def plot_layer3(self, event_number, ax=None, save_to_pdf = False, file = "layer3.pdf"):
        event = self.cells[event_number]
        layer3 = event[event.l == 3]

        min_x = min(layer3.x.to_numpy()) - 36
        max_x = max(layer3.x.to_numpy()) + 36
        min_y = min(layer3.y.to_numpy()) - 18
        max_y = max(layer3.y.to_numpy()) + 18

        x_bins = abs(max_x - min_x) / 72
        y_bins = abs(max_y - min_y) / 36
        if x_bins == 0: x_bins = 3
        if y_bins == 0: y_bins = 3


        if ax is None:
            fig, ax = plt.subplots()

        hist, xedges, yedges, im = ax.hist2d(layer3.x.to_numpy(), layer3.y.to_numpy(), bins=(int(x_bins), int(y_bins)), range=[[min_x, max_x], [min_y, max_y]], weights=layer3.e.to_numpy())
        ax.set_xlabel("layer 3 " + " x")
        ax.set_ylabel("y")
        cbar = plt.colorbar(im)
        cbar.set_label('Energy', rotation=270, labelpad=15)  



        if save_to_pdf:    
            plt.savefig(file)




    def plot_layer4(self, event_number, ax=None, save_to_pdf = False, file = "layer4.pdf"):
        event = self.cells[event_number]
        layer4 = event[event.l == 4]

        if len(layer4) > 1:
            min_x = min(layer4.x.to_numpy()) - 72
            max_x = max(layer4.x.to_numpy()) + 72
            min_y = min(layer4.y.to_numpy()) - 72
            max_y = max(layer4.y.to_numpy()) + 72

            x_bins = abs(max_x - min_x) / 144
            y_bins = abs(max_y - min_y) / 144
  

            print(x_bins, y_bins)

        else:
            min_x = -1152
            max_x = 1152
            min_y = -1152
            max_y = 1152

            x_bins = 16
            y_bins = 16

        if x_bins == 1 or y_bins == 1:
            x_bins = x_bins + 2 
            y_bins = y_bins + 2
            min_x = min_x - 144
            max_x = max_x + 144
            min_y = min_y - 144
            max_y = max_y + 144


        if ax is None:
            fig, ax = plt.subplots()

        hist, xedges, yedges, im = ax.hist2d(layer4.x.to_numpy(), layer4.y.to_numpy(), bins=(int(x_bins), int(y_bins)), range=[[min_x, max_x], [min_y, max_y]], weights=layer4.e.to_numpy())
        ax.set_xlabel("layer 4 " + " x")
        ax.set_ylabel("y")
        cbar = plt.colorbar(im)
        cbar.set_label('Energy', rotation=270, labelpad=15)  



        if save_to_pdf:    
            plt.savefig(file)



    def plot_layer5(self, event_number, ax=None, save_to_pdf = False, file = "layer5.pdf"):
        event = self.cells[event_number]
        layer5 = event[event.l == 5]
        if len(layer5) > 1:

            min_x = min(layer5.x.to_numpy()) - 72
            max_x = max(layer5.x.to_numpy()) + 72
            min_y = min(layer5.y.to_numpy()) - 72
            max_y = max(layer5.y.to_numpy()) + 72

            x_bins = abs(max_x - min_x) / 144
            y_bins = abs(max_y - min_y) / 144


        else:
            min_x = -1152
            max_x = 1152
            min_y = -1152
            max_y = 1152

            x_bins = 16
            y_bins = 16

        if x_bins == 1 or y_bins == 1:
            x_bins = x_bins + 2
            y_bins = y_bins + 2
            min_x = min_x - 144
            max_x = max_x + 144
            min_y = min_y - 144
            max_y = max_y + 144

        if ax is None:
            fig, ax = plt.subplots()

        hist, xedges, yedges, im = ax.hist2d(layer5.x.to_numpy(), layer5.y.to_numpy(), bins=(int(x_bins), int(y_bins)), range=[[min_x, max_x], [min_y, max_y]], weights=layer5.e.to_numpy())
        ax.set_xlabel("layer 5 " + " x")
        ax.set_ylabel("y")
        cbar = plt.colorbar(im)
        cbar.set_label('Energy', rotation=270, labelpad=15)  




        if save_to_pdf:    
            plt.savefig(file)



    def plot_layer6(self, event_number, ax=None, save_to_pdf = False, file = "layer6.pdf"):
        event = self.cells[event_number]
        layer6 = event[event.l == 6]

        if len(layer6) > 1:
            min_x = min(layer6.x.to_numpy()) - 144
            max_x = max(layer6.x.to_numpy()) + 144
            min_y = min(layer6.y.to_numpy()) - 144
            max_y = max(layer6.y.to_numpy()) + 144

            x_bins = abs(max_x - min_x) / 288
            y_bins = abs(max_y - min_y) / 288


        else:
            min_x = -1152
            max_x = 1152
            min_y = -1152
            max_y = 1152

            x_bins = 8
            y_bins = 8

        if x_bins == 1 or y_bins == 1:
            x_bins = x_bins + 2
            y_bins = y_bins + 2
            min_x = min_x - 288
            max_x = max_x + 288
            min_y = min_y - 288
            max_y = max_y + 288


        if ax is None:
            fig, ax = plt.subplots()

        hist, xedges, yedges, im = ax.hist2d(layer6.x.to_numpy(), layer6.y.to_numpy(), bins=(int(x_bins), int(y_bins)), range=[[min_x, max_x], [min_y, max_y]], weights=layer6.e.to_numpy())
        ax.set_xlabel("layer 6 " + " x")
        ax.set_ylabel("y")
        cbar = plt.colorbar(im)
        cbar.set_label('Energy', rotation=270, labelpad=15)  



        if save_to_pdf:    
            plt.savefig(file)




    #plotting layers together -----------------------------------------------------------------------
    def plot_event_layers(self, event_number, save_to_pdf = False, file = "layers.pdf"):
        fig, ax = plt.subplots(3, 2, figsize=(8.5, 11))

        self.plot_layer1(event_number, ax[0,0])
        self.plot_layer2(event_number, ax[0,1])
        self.plot_layer3(event_number, ax[1,0])
        self.plot_layer4(event_number, ax[1,1])
        self.plot_layer5(event_number, ax[2,0])
        self.plot_layer6(event_number, ax[2,1])

        plt.tight_layout()
        if save_to_pdf:
            plt.savefig(file)
        else:
            return fig



    '''
    def save_to_pdf(self):
        """Save all the figures to a single PDF file."""
        with PdfPages(self.pdf_filename) as pdf:
            # Add figure 1
            fig1 = self.plot_figure_1()
            pdf.savefig(fig1)
            plt.close(fig1)
            
            # Add figure 2
            fig2 = self.plot_figure_2()
            pdf.savefig(fig2)
            plt.close(fig2)

    '''

