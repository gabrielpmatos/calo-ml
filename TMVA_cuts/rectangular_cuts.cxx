#include <iostream>
#include <fstream> 
#include "TCut.h"
#include "TFile.h"
#include "TSystem.h"
#include "TTree.h"
#include "TMVA/Factory.h"
#include "TMVA/DataLoader.h"
#include "TMVA/MethodCuts.h"



//following the example at https://people.na.infn.it/~lista/Statistics/code/04-TMVA/TMVAnalysis.C
void load_data(){
   //open file and retrieve trees
   std::string filename = "pi0_ssv_100k.root";
   // std::string directory = "/eos/home-t/tbenioff/VLL_Cut/src/samples/shower-shapes/shower-shapes/";
   // std:: string full_name = directory + filename; 
   
   auto inputbackground = TFile::Open("/eos/home-t/tbenioff/VLL_Cut/src/samples/shower-shapes/shower-shapes/pi0_ssv_100k.root");
   auto inputsignal = TFile::Open("/eos/home-t/tbenioff/VLL_Cut/src/samples/shower-shapes/shower-shapes/gamma_ssv_100k.root");
   if (!inputsignal || inputsignal->IsZombie()) {
      std::cerr << "Error: Could not open the file!" << std::endl;
      return;
   } 

   inputbackground->ls(); 
   TTree *signal = (TTree*)inputsignal->Get("shower_shapes");
   if (!signal) {
      std::cerr << "Error: Could not retrieve signaltree!" << std::endl;
      inputsignal->Close(); // Close the file if needed
      return;
   }
   TTree *background = (TTree*)inputbackground->Get("shower_shapes");
   signal->Print(); 
   // load trees into TMVA
   
   // TMVA::DataLoader loader{"mydataloader"};
   // loader.AddSignalTree(shower_shapes);
   // Create a new root output file.
   TString outfileName = "TMVA_cut.root";
   TFile* outputFile = TFile::Open( outfileName, "RECREATE" );
   
   TMVA::DataLoader *loader = new TMVA::DataLoader("mydataloader");
   
   loader->AddSignalTree(signal, 1.0);
   loader->AddBackgroundTree(background, 1.0);

   //
   // The first argument is the base of the name of all the
   // weightfiles in the directory weight/ 
   //
   // The second argument is the output file for the training results
   
// global event weights (see below for setting event-wise weights)

   // factory->AddSignalTree  (shower_shapes,  1 );
   
   // Define the input variables that shall be used for the MVA training
   // note that you may also use variable expressions, such as: "3*var1/var2*abs(var3)"
   // [all types of expressions that can also be parsed by TTree::Draw( "expression" )]
   // loader->AddVariable("R_had1", 'F');
   loader->AddVariable("R_had", 'F');
   loader->AddVariable("f3", 'F');
   loader->AddVariable("R_eta", 'F');
   loader->AddVariable("w_eta2", 'F');
   loader->AddVariable("R_phi", 'F');
   loader->AddVariable("w_stot", 'F');
   loader->AddVariable("w_s3", 'F');
   loader->AddVariable("f_side", 'F');
   loader->AddVariable("dE_s", 'F');
   loader->AddVariable("E_ratio", 'F');
   loader->AddVariable("f1", 'F');

   TCut mycuts = "(!TMath::IsNaN(R_had) && !TMath::IsNaN(f3) && !TMath::IsNaN(R_eta) && !TMath::IsNaN(w_eta2) && "
                 "!TMath::IsNaN(R_phi) && !TMath::IsNaN(w_stot) && !TMath::IsNaN(w_s3) && !TMath::IsNaN(f_side) && "
                 "!TMath::IsNaN(dE_s) && !TMath::IsNaN(E_ratio) && !TMath::IsNaN(f1))";
   TCut mycutb = mycuts; 
 loader->PrepareTrainingAndTestTree(mycuts, mycutb, "nTrain_Signal=0:nTrain_Background=0:SplitMode=Random:NormMode=NumEvents:!V");

   // Create the factory object. Later you can choose the methods
   // whose performance you'd like to investigate. The factory will
   // then run the performance analysis for you.
   TMVA::Factory *factory = new TMVA::Factory( "TMVAnalysis", outputFile, Form("!V:%sColor", gROOT->IsBatch()?"!":"") );
   // tell the factory to use all remaining events in the trees after training for testing:
   

   factory->BookMethod(loader, TMVA::Types::kCuts, "CutsGA",
                         "!H:!V:FitMethod=GA:EffSel:Steps=30:Cycles=3:PopSize=100:SC_steps=10:SC_rate=5:SC_factor=0.95:VarProp=FSmart" );
                        // ---- Now you can tell the factory to train, test, and evaluate the MVAs

   // Train MVAs using the set of training events
   factory->TrainAllMethods();

   // ---- Evaluate all MVAs using the set of test events
   factory->TestAllMethods();

   // ----- Evaluate and compare performance of all configured MVAs
   factory->EvaluateAllMethods();    

   // -----------------------------------------------------------

   TMVA::MethodCuts *methodCuts = dynamic_cast<TMVA::MethodCuts*>(factory->GetMethod("mydataloader", "CutsGA"));
    
   outputFile->Close();

   std::cout << "==> Wrote root file: " << outputFile->GetName() << std::endl;
   std::cout << "==> TMVAnalysis is done!" << std::endl;      

   // Clean up
   delete factory;
}

int main() {
    load_data();
    return 0;
}

