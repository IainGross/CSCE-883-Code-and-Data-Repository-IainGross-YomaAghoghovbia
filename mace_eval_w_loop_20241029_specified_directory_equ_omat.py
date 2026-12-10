'''
# >>> PUT THIS AT THE VERY TOP OF YOUR SCRIPT (before other imports)
import io
import torch

# Force torch.load to always map tensors to CPU
_orig_torch_load = torch.load
def _torch_load_cpu(f, *args, **kwargs):
    # If a map_location was provided, keep it; otherwise force CPU
    if 'map_location' not in kwargs:
        kwargs['map_location'] = 'cpu'
    return _orig_torch_load(f, *args, **kwargs)
torch.load = _torch_load_cpu

# Force torch.jit.load to use CPU map_location by default
_orig_jit_load = torch.jit.load
def _jit_load_cpu(f, *args, **kwargs):
    if 'map_location' not in kwargs:
        kwargs['map_location'] = 'cpu'
    return _orig_jit_load(f, *args, **kwargs)
torch.jit.load = _jit_load_cpu

# Also hide CUDA devices from PyTorch (optional but sometimes useful)
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # make CUDA invisible to libraries
# <<< end patch
'''

from pymatgen.core import structure
import numpy as np
#from chgnet.model.model import CHGNet
#from chgnet.model import StructOptimizer
import os
import random
from numpy import linalg as LA

#from fairchem.core import OCPCalculator  # For finetuned model


#from fairchem.core.common.relaxation.ase_utils import OCPCalculator
#from fairchem.core.models.model_registry import model_name_to_local_file
#checkpoint_path = model_name_to_local_file('EquiformerV2-153M-S2EF-OC20-All+MD', local_cache='/tmp/fairchem_checkpoints/')

#from sevenn.calculator import SevenNetCalculator
from tace.interface.ase import TACEAseCalc
#from mace.calculators import mace_mp
#from mace.calculators import MACECalculator

from ase.io import read

#load mattersim
#import torch
#from mattersim.forcefield import MatterSimCalculator
#device = "cuda" if torch.cuda.is_available() else "cpu"


home = os.getcwd()

output_subfolder = "Tece"

#list to read structure directories

structure_dir="list_to_process"

# Randomly pick num_random supercell displaced configurations from the pool

num_random=30



# ------------------------------------------------------------



#Load CHGNet model
#chgnet=CHGNet.load()

#load pretrained mace
#calc=mace_mp(model="large", dispersion=False, default_dtype="float64", device='cuda')
#load a trained mace model
#calc=MACECalculator(model_path=trained_path, model_paths=None, device=device)
#calc=MACECalculator(model_path='/work/hulab/DATABASE/OQMD/41_phonon_database/3_MLP_training/1_mace/3_train_dataset_338k/1_fine_tuning/batch_size_32/1st_10_epoch/MACE.model', model_paths=None, device='cuda')

#load pretrained equiformerv2
#checkpoint_path = model_name_to_local_file('EquiformerV2-31M-S2EF-OC20-All+MD', local_cache='/tmp/fairchem_checkpoints/') # Update with the correct path
#calc = OCPCalculator(checkpoint_path=checkpoint_path, cpu=True)  # Set cpu=True if running on CPU

#Load mattersim pretrained
#calc= MatterSimCalculator(load_path="MatterSim-v1.0.0-5M.pth", device=device)

#Load equiformerV2 finetuned model on OMAT and MPTraj
#calc = OCPCalculator(checkpoint_path="/work/aghoghoo/ENVs/fairchem_env/eqV2_153M_omat.pt", cpu=False)

### Load Mace Pretrained new
#model_path='/work/hulab/DATABASE/OQMD/41_phonon_database/3_MLP_training/1_mace/3_train_dataset_338k/5a_fine_tuning_mpa-0/batch_size_4_gpu/1st_20_epoch/successful_training_on_Theia/MACE_ft_medium_mpa_0.model'
#calc = MACECalculator(model_path=model_path, model_paths=None, device='cpu')

#load seveneNet
#calc = SevenNetCalculator(model="7net-omni-i12", modal='mpa', device="cpu", enable_cueq=True)

#load TECE
calc = TACEAseCalc(model="/work/aghoghoo/ENVs/TECE/TECE-OAM-RRA-1.0.pt", dtype="float32", device="cuda", fidelity_idx=0)

#calc = SevenNetCalculator(model="/work/hulab/DATABASE/OQMD/23a_chiral_topological_phonons/1_chiral_phonons_examples/Na(Nb3Te4)2/MatterGen_Na(Nb3Te4)2_8946432576/SG143/11_mlp_sevennet/fine-tuned-7net-i8_9th_high_res/model_by_Yoma/9th_round_530data_ft_checkpoint_best_epoch493.pth", modal='mpa', device="cpu", enable_cueq=True)

#print("parameters:", sum(p.numel() for p in calc.model.parameters()), " cutoff:", calc.cutoff, " modal:", calc.modal)
# ------------------------------------------------------------



#Load vasprun reference file
with open('vasprun_ref.xml','rt') as in_file:
	xml=str(in_file.read())

# Delete previous random poscar ids
if os.path.exists("random_POSCAR_ids.txt"):
    os.remove("random_POSCAR_ids.txt")

# loop over the structure list
structure_dir_np=np.loadtxt(structure_dir, dtype=str)

ik = 0
for id in structure_dir_np:
    ik = ik + 1
    print('processing structure ', ik, id[0], id[-1], ' ......')
    os.chdir(id[-1])

    # Create the output folder inside each directory path
    output_dir = os.path.join(id[-1], output_subfolder)
    os.makedirs(output_dir, exist_ok=True)


    #Get all poscar file names and randomly select num_random
    get_list_of_files=os.listdir('./')
    POSCAR_list=[]
    for j in get_list_of_files:
        splitj=j.split('-')
        if j.split('-')[0]=='POSCAR' and len(j.split('-'))==2:
            POSCAR_list.append([j,splitj[1]])
    randomize=np.arange(len(POSCAR_list))
    np.random.shuffle(randomize)
    POSCAR_list=np.array(POSCAR_list)
    POSCAR_list=POSCAR_list[randomize]
    POSCAR_list=POSCAR_list[:num_random]

    #Write random poscar ids
    os.chdir(home)
    with open('random_POSCAR_ids.txt','a') as in_file:
        in_file.write(id[0]+' '+' '.join(i.lstrip('0') for i in POSCAR_list[:,1]))
        in_file.write('\n')
    
    # Delete previous vasprun files if any exist
    os.chdir(id[-2])
    get_list_of_files=os.listdir('./')
    for j in get_list_of_files:
        splitj=j.split('-')
        if j.split('-')[0]=='vasprun.xml' and len(j.split('-'))==2:
            os.remove(j)
            
    # Now loop over POSCAR
    for disp in POSCAR_list:
        os.chdir(id[-1])
        with open(disp[0], 'rt') as in_file:
            text = str(in_file.read()).splitlines()

        #"""
        xx, yx, zx = [float(s) for s in text[2].split()]
        xy, yy, zy = [float(s) for s in text[3].split()]
        xz, yz, zz = [float(s) for s in text[4].split()]
        psc_bravis = np.transpose(np.array([[xx, xy, xz], [yx, yy, yz], [zx, zy, zz]]))
        element_list = [str(s) for s in text[5].split()]
        natoms = [int(s) for s in text[6].split()]
        numatoms = np.sum(natoms)

        psc_element = []
        for j in range(len(natoms)):
            for k in range(natoms[j]):
                psc_element.append(element_list[j])
        psc_position = []
        for j in range(8, 8 + numatoms):
            atomcoords = [float(s) for s in text[j].split()]
            a, b, c = atomcoords[0], atomcoords[1], atomcoords[2]
            psc_position.append([a, b, c])
        psc_position = np.array(psc_position).reshape((numatoms, 3))

        #psc_structure = structure.Structure(psc_bravis, psc_element, psc_position)
	#"""

        psc_structure=read(disp[0])
        psc_structure.calc=calc


        # Predict properties
        #prediction = chgnet.predict_structure(psc_structure)
        #energy=prediction["energy"[0]]
        #forces=prediction["force"[0]]
        #stresses=prediction["stress"[0]]
        forces=psc_structure.get_forces()

        
        os.chdir(id[-2])
        
        
        # Write as xml file (this is a lengthy code, need to add energy!)
        xxi,xyi,xzi,yxi,yyi,yzi,zxi,zyi,zzi=LA.inv([[xx,xy,xz],[yx,yy,yz],[zx,zy,zz]]).flatten() 
        xml2=xml.splitlines()
        start1=(xml2.index('  <varray name="positions" >'))+1
        stop1=start1+50
        del[xml2[start1:stop1]]
        for k in range(len(psc_position)):
            a=str(psc_position[k][0])
            b=str(psc_position[k][1])
            c=str(psc_position[k][2])
            d=start1+k
            xml2.insert(d,"	  <v> "+a+" "+b+" "+c+" </v>")
            
        start2=(xml2.index('   <varray name="positions" >'))+1
        stop2=start2+50
        del[xml2[start2:stop2]]
        for k in range(len(psc_position)):
            a=str(psc_position[k][0])
            b=str(psc_position[k][1])
            c=str(psc_position[k][2])
            d=start2+k
            xml2.insert(d,"	   <v> "+a+" "+b+" "+c+" </v>")
            
        start3=(xml2.index('  <varray name="forces" >'))+1
        stop3=start3+50
        del[xml2[start3:stop3]]
        for k in range(len(forces)):
            a=str(forces[k][0])
            b=str(forces[k][1])
            c=str(forces[k][2])
            d=start3+k
            xml2.insert(d,"	  <v> "+a+" "+b+" "+c+" </v>")
            
        start4=(xml2.index('  <varray name="positions " >'))+1
        xml2[start4-1]='  <varray name="positions" >'
        stop4=start4+50
        del[xml2[start4:stop4]]
        for k in range(len(psc_position)):
            a=str(psc_position[k][0])
            b=str(psc_position[k][1])
            c=str(psc_position[k][2])
            d=start4+k
            xml2.insert(d,"	  <v> "+a+" "+b+" "+c+" </v>")
            
        start5=(xml2.index('   <varray name="basis" >'))+1
        stop5=start5+3
        del[xml2[start5:stop5]]
        xml2.insert(start5,"	<v> "+str(xx)+" "+str(yx)+" "+str(zx)+" </v>")
        xml2.insert(start5+1,"	  <v> "+str(xy)+" "+str(yy)+" "+str(zy)+" </v>")
        xml2.insert(start5+2,"	  <v> "+str(xz)+" "+str(yz)+" "+str(zz)+" </v>")
        
        start6=(xml2.index('   <varray name="rec_basis" >'))+1
        stop6=start6+3
        del[xml2[start6:stop6]]
        xml2.insert(start6,"	<v> "+str(xxi)+" "+str(yxi)+" "+str(zxi)+" </v>")
        xml2.insert(start6+1,"	  <v> "+str(xyi)+" "+str(yyi)+" "+str(zyi)+" </v>")
        xml2.insert(start6+2,"	  <v> "+str(xzi)+" "+str(yzi)+" "+str(zzi)+" </v>")
        
        start7=(xml2.index('    <varray name="basis" >'))+1
        stop7=start7+3
        del[xml2[start7:stop7]]
        xml2.insert(start7,"	<v> "+str(xx)+" "+str(yx)+" "+str(zx)+" </v>")
        xml2.insert(start7+1,"	  <v> "+str(xy)+" "+str(yy)+" "+str(zy)+" </v>")
        xml2.insert(start7+2,"	  <v> "+str(xz)+" "+str(yz)+" "+str(zz)+" </v>")
        
        start8=(xml2.index('    <varray name="rec_basis" >'))+1
        stop8=start8+3
        del[xml2[start8:stop8]]
        xml2.insert(start8,"	<v> "+str(xxi)+" "+str(yxi)+" "+str(zxi)+" </v>")
        xml2.insert(start8+1,"	  <v> "+str(xyi)+" "+str(yyi)+" "+str(zyi)+" </v>")
        xml2.insert(start8+2,"	  <v> "+str(xzi)+" "+str(yzi)+" "+str(zzi)+" </v>")
        
        start9=(xml2.index('   <varray name="basis " >'))+1
        xml2[start9-1]='   <varray name="basis" >'
        stop9=start9+3
        del[xml2[start9:stop9]]
        xml2.insert(start9,"	<v> "+str(xx)+" "+str(yx)+" "+str(zx)+" </v>")
        xml2.insert(start9+1,"	  <v> "+str(xy)+" "+str(yy)+" "+str(zy)+" </v>")
        xml2.insert(start9+2,"	  <v> "+str(xz)+" "+str(yz)+" "+str(zz)+" </v>")
        
        start10=(xml2.index('   <varray name="rec_basis " >'))+1
        xml2[start10-1]='	<varray name="rec_basis" >'
        stop10=start10+3
        del[xml2[start10:stop10]]
        xml2.insert(start10,"	 <v> "+str(xxi)+" "+str(yxi)+" "+str(zxi)+" </v>")
        xml2.insert(start10+1,"	   <v> "+str(xyi)+" "+str(yyi)+" "+str(zyi)+" </v>")
        xml2.insert(start10+2,"	   <v> "+str(xzi)+" "+str(yzi)+" "+str(zzi)+" </v>")
        
        start11=(xml2.index('   <field type="int">atomtype</field>'))+2
        stop11=start11+50
        del[xml2[start11:stop11]]
        for j in range(numatoms):
            xml2.insert(start11,"	 <rc><c>Si</c><c>	1</c></rc>")

        vol="1081.29261543"
        start12=(xml2.index('   <i name="volume">   6478.05323958 </i>'))
        del[xml2[start12]]
        xml2.insert(start12,'   <i name="volume">   '+vol+' </i>')
        
        start13=(xml2.index('    <i name="volume">   6478.05323958 </i>'))
        del[xml2[start13]]
        xml2.insert(start13,'	 <i name="volume">	 '+vol+' </i>')
        
        start14=(xml2.index('   <i name="volume ">   6478.05323958 </i>'))
        del[xml2[start14]]
        xml2.insert(start14,'	<i name="volume">	'+vol+' </i>')
        
        #Save to Text Files
        output_file_path = os.path.join(output_dir, f'vasprun.xml-{disp[1]}')
        with open(output_file_path,'w') as in_file:
            for k in xml2:
                in_file.write(k+"\n")



