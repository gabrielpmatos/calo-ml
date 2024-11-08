#include <iostream>
#include <fstream> 
#include <sstream>

#include "TCut.h"
#include "TFile.h"
#include "TLine.h"
#include "TSystem.h"
#include "TTree.h"
#include "TKey.h"      
#include "TH1.h"       
#include "TString.h" 
#include "TCanvas.h" 
#include "TObjString.h"
#include "TLatex.h"



std::vector<std::map<TString, TString>> read_xml() {
    std::vector<std::map<TString, TString>> variable_cuts;
    std::ifstream file("/eos/home-t/tbenioff/VLL_Cut/src/cuts_table.txt");

    if (file.is_open()) {
        std::string line;

        // Read the first line as headers
        if (std::getline(file, line)) {
            std::istringstream header_stream(line);
            std::vector<TString> headers;
            std::string header;
            while (header_stream >> header) {
                headers.push_back(header);  // Store each header as a TString
            }

            // Read each line for row data
            while (std::getline(file, line)) {
                std::istringstream line_stream(line);
                std::map<TString, TString> row_data;
                std::string value;

                // For each header, read a corresponding value
                for (size_t i = 0; i < headers.size(); ++i) {
                    if (line_stream >> value) {
                        row_data[headers[i]] = value;  // Assign value directly without stripping
                    } else {
                        row_data[headers[i]] = "0.0";  
                    }
                }

                variable_cuts.push_back(row_data);
            }
        }
        file.close();
    } 
    return variable_cuts; 
}

int main() {
    //TFile *input(0);
    std::vector<std::map<TString, TString>> variable_cuts = read_xml(); 
    std::map<TString, TString> target_row;  
    
    for (const auto& row : variable_cuts) {
        // Check if "effS" exists and == 0.9
        auto it = row.find("effS");
        if (it != row.end() && it->second == "0.9") {
            target_row =  row;  // Return the matching row
        }

    }
    
    auto input = TFile::Open("/eos/home-t/tbenioff/VLL_Cut/build/TMVA_cut_.root");
    input->ls();
    TTree *inputinfo = (TTree*)input->Get("mydataloader");
    inputinfo->ls();
    TDirectoryFile *methodCutsDir = (TDirectoryFile*)input->Get("mydataloader/Method_Cuts");
    //also has variables and correlation 
    methodCutsDir->ls();
    //plotting histograms
    TDirectoryFile *cutsGADir = (TDirectoryFile*)methodCutsDir->Get("CutsGA");
    cutsGADir->ls(); 
    
    //std::ofstream cutsFile("cuts.txt");

    std::map<TString, TH1F*> signalHistograms;
    
    TIter next(cutsGADir->GetListOfKeys());
    TKey *key;
    while ((key = (TKey*)next())) {
        TObject *obj = key->ReadObj();
        if (obj->InheritsFrom("TH1")) {
            TH1 *hist = (TH1*)obj;
            
            
            TCanvas *c = new TCanvas(hist->GetName(), hist->GetTitle(), 800, 600);
            
            
            TString histName = hist->GetName();
            if (histName.Contains("Signal")) {
                TString varName = histName(0, histName.Index("__"));
                std::cout<<varName;
                auto it = target_row.find(varName);
                if (it != target_row.end()) {
                    TString value = it->second; // Get the corresponding value
                    std::cout << "Value from target_row for " << varName << ": " << value << std::endl;
                    
                    TString stripval = value;
                    stripval.ReplaceAll("<", "");
                    stripval.ReplaceAll(">", "");
                    
                    hist->Draw(); // Draw the histogram
                    TLine *line = new TLine(std::stod(stripval.Data()), hist->GetMinimum(), std::stod(stripval.Data()), hist->GetMaximum());
                    std::cout<<"maximum Value: " << hist->GetXaxis()->GetXmax() << std::endl;
                    
                    hist->SetTitle(Form("90 Percent Signal Efficiency %s", varName.Data()));

                    TLatex latex;
                    latex.SetTextColor(kRed);  // Set the text color (optional)
                    latex.SetTextSize(0.04); 
                    latex.DrawLatex((hist->GetXaxis()->GetXmax() - hist->GetXaxis()->GetXmin())*(9.0/10.0),(hist->GetMaximum()*(4.0/5.0)),Form("%s", value.Data()));
                    if (std::stod(stripval.Data()) > hist->GetXaxis()->GetXmax() || std::stod(stripval.Data()) < hist->GetXaxis()->GetXmax()) {
                        continue; 
                    }
                    else {
                        //latex.DrawLatex(std::stod(stripval.Data()),(hist->GetMaximum()*(4.0/5.0)),Form("%s %f", varName.Data(), value.Data()));
                        line->SetLineColor(kRed);
                        line->Draw("same");
                    }
                    
                    c->Update();  // Update the canvas 
                    c->SaveAs(histName + ".png"); // Save as .png
                    
                    delete c; // Clean up the canvas
                    delete line; 
                }
                
            }
            
            
        }
    }
 
 
    return 0;       // }
}
   // cutsFile.close();




