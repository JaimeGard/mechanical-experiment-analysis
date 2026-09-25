# -*- coding: utf-8 -*-
"""
Created on Wed Jan 18 16:47:18 2023

@author: jose1
"""

#Import
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import re
from io import StringIO
# import seaborn as sns  # Solo se necesita para los graficos boxplot comentados al final.
from scipy import optimize

script_dir = Path(__file__).resolve().parent


def extract_sample_info(file_path):
    folder = file_path.parent.name if file_path.parent != script_dir else "Raiz"
    stem = file_path.stem
    name = stem

    for token in ("Descarga", "descarga", "Carga", "carga", "Unload", "unload", "Load", "load"):
        name = name.replace(token, "", 1)

    name = name.replace("+", "-").strip("-_ ")
    if not name:
        name = stem

    rep_match = re.search(r"(\d+)$", name)
    rep = rep_match.group(1) if rep_match else name[-1]

    return folder, name, rep


def test_name_from_amplitude(amplitude, file_path):
    if amplitude is not None:
        if amplitude < 0:
            return "Unload"
        if amplitude > 0:
            return "Load"

    lower_name = file_path.stem.lower()
    if "descarga" in lower_name or "unload" in lower_name:
        return "Unload"
    if "carga" in lower_name or "load" in lower_name:
        return "Load"
    return None


def read_mach_sections(file_path):
    sections = []
    amplitude = None
    rows = []
    reading_data = False

    with file_path.open("r", encoding="utf-8", errors="ignore") as text_file:
        for raw_line in text_file:
            line = raw_line.rstrip("\n")

            if line.startswith("Amplitude, mm:"):
                value = line.split(":", 1)[1].strip()
                try:
                    amplitude = float(value)
                except ValueError:
                    amplitude = None
                continue

            if line.startswith("Time, s"):
                rows = [line]
                reading_data = True
                continue

            if reading_data and line.startswith("<END DATA>"):
                test_name = test_name_from_amplitude(amplitude, file_path)
                data = pd.read_csv(StringIO("\n".join(rows)), sep="\t", header=0, usecols=[0, 1, 2])
                data.columns = ["Time", "Position", "Force"]
                data = data.apply(pd.to_numeric, errors="coerce").dropna()
                if not data.empty:
                    sections.append((test_name, data))
                rows = []
                reading_data = False
                continue

            if reading_data:
                rows.append(line)

    if reading_data and rows:
        test_name = test_name_from_amplitude(amplitude, file_path)
        data = pd.read_csv(StringIO("\n".join(rows)), sep="\t", header=0, usecols=[0, 1, 2])
        data.columns = ["Time", "Position", "Force"]
        data = data.apply(pd.to_numeric, errors="coerce").dropna()
        if not data.empty:
            sections.append((test_name, data))

    return sections


def trim_unload_position_hold(data, test_name, tolerance_fraction=0.01):
    if test_name != "Unload" or data.empty:
        return data

    positions = data["Position"].to_numpy()
    position_range = positions.max() - positions.min()
    if position_range <= 0:
        return data

    max_position = positions.max()
    tolerance = max(position_range * tolerance_fraction, 5e-5)
    hold_mask = positions >= max_position - tolerance

    start = 0
    end = len(data)

    while start < end and hold_mask[start]:
        start += 1

    while end > start and hold_mask[end - 1]:
        end -= 1

    trimmed = data.iloc[start:end].copy()
    removed = len(data) - len(trimmed)
    if removed:
        print(f"Se quitaron {removed} puntos verticales de descarga.")

    return trimmed


def select_active_unload(data):
    if data.empty:
        return data

    max_force_position = data["Force(N)"].idxmax()
    active = data.loc[max_force_position:].copy()
    if len(active) < len(data):
        removed = len(data) - len(active)
        print(f"Se quitaron {removed} puntos iniciales antes de la descarga activa.")

    return active

#%% Imputs solicitados al usuario

print("\nPoisson ratio\n Resina = 0.17\n")
poissons =  float(input("Enter poisson value of your samples: ")) #PLA 0.36
print("\nradius indenter\nDiamond = 0.01184 [mm]\nLab = 0.02346[mm]   ")
radius =  float(input("Enter the radius of your indenter: ")) #0.023mm;3.175mm

#%% Lectura de datos originales

# All_x_y, here we are going to save everything
all_x_y = pd.DataFrame()

#We look into the script folder and subfolders and get all .txt
files = sorted(
    file_path
    for file_path in script_dir.rglob("*.txt")
    if "__pycache__" not in file_path.parts
)

if not files:
    raise FileNotFoundError(f"No se encontraron archivos .txt en {script_dir}")

for file_path in files:
    file = file_path.name

    sections = read_mach_sections(file_path)
    if not sections:
        print(f"No se encontro la tabla de datos en {file}. Se omite.")
        continue

    folder, name, rep = extract_sample_info(file_path)

    for test_name, data in sections:
        data = trim_unload_position_hold(data, test_name)
        if data.empty:
            print(f"La limpieza dejo sin datos a {folder}/{name}. Se omite.")
            continue

        if test_name is None:
            max_force_index = int(np.argmax(data["Force"].to_numpy()))
            test_values = ["Load"]*len(data.iloc[:max_force_index + 1]) + ["Unload"]*len(data.iloc[max_force_index + 1:])
        else:
            test_values = [test_name]*len(data)

        # Now we say force = 0 at the end value.
        data = data.copy()
        data["Force"] = data["Force"] - data["Force"].min()
        data["Force"] = data["Force"]*0.00980665 #Convert to from gram-force to N

        x = data["Position"].to_numpy()
        y = data["Force"].to_numpy()

        #Smooth of curve
        kernel_size = 20
        kernel = np.ones(kernel_size) / kernel_size
        y_fix = np.convolve(y, kernel, mode='same')

        #Fix the Smooth to start from the beginning of the data and not before
        first_matches = np.where(y_fix>=y.min())[0]
        first_value = first_matches[0] if len(first_matches) else 0

        x = x[first_value:]
        y = y_fix[first_value:]
        test_values = test_values[first_value:]

        #Plot to ensure is OK
        plt.plot(data["Position"],data["Force"],color="Black",alpha=0.5)
        if "Unload" in test_values:
            plt.plot(x[np.array(test_values) == "Unload"], y[np.array(test_values) == "Unload"], color="C1", label="Descarga")
        if "Load" in test_values:
            plt.plot(x[np.array(test_values) == "Load"], y[np.array(test_values) == "Load"], color="Red", label="Carga")

        #Now we save everything in all_x_y Data Frame.
        data_test = np.array([folder]*len(x))
        data_test = np.vstack((data_test, [name]*len(x)))
        data_test = np.vstack((data_test, [rep]*len(x)))
        data_test = np.vstack((data_test, test_values))
        data_test = np.vstack((data_test,
                               x.T))
        data_test = np.vstack((data_test,
                               y.T))
        data_test = data_test.T

        arr3 = pd.DataFrame(data_test, columns=['Folder','Name','Rep','Test','Position(mm)','Force(N)'])

        all_x_y = pd.concat([all_x_y, arr3], ignore_index=True)

    plt.title(str(file_path.parent.name) + " - " + file)
    plt.xlabel("Position [mm]")
    plt.ylabel("Force [N]")
    plt.xlim(0,None)
    plt.legend()
    plt.show()

    all_x_y['Force(N)'] = all_x_y['Force(N)'].astype(float)
    all_x_y['Position(mm)'] = all_x_y['Position(mm)'].astype(float)
    
#%% Save the data

if all_x_y.empty:
    raise ValueError("No se pudo leer ningun archivo .txt valido.")

all_x_y.to_csv(script_dir / "all_x_y.csv", index=False)

#%% Get the data

all_x_y = pd.read_csv(script_dir / "all_x_y.csv", dtype={"Folder": str, "Name": str, "Rep": str})

#%% Now we are going to process the data

fig = plt.figure(figsize=(5,4), dpi=300)

#Def of the function for Hf
def linfunc(x1, A, B):
    fun = A*x1+B
    return fun

#Def of the function to Fit de unload
def powfunc(x1, A, B):
    fun = A*((x1-B)**(m))
    return fun

all_data = pd.DataFrame()

for (folder, name), data_group in all_x_y.groupby(["Folder", "Name"], sort=True):
    name_label = str(name)
    
    #Data Full to graph all the info
    data_full = data_group
    
    #Data to just work with the unload
    data = data_group[data_group["Test"] == "Unload"]
    data = select_active_unload(data)
    
    #We just work with the active unload
    data_fix = data[
                    data["Force(N)"] >= data["Force(N)"].max()/2]

    if data_fix.empty:
        print(f"No hay datos de descarga validos para {folder}/{name}. Se omite.")
        continue
    
    #We work with Numpy, faster
    x = data_fix["Position(mm)"].to_numpy()
    y = data_fix["Force(N)"].to_numpy()
    
    #We plot everything
    plt.plot(data_full["Position(mm)"],data_full["Force(N)"])
    plt.plot(data["Position(mm)"],data["Force(N)"])
    plt.plot(x,y)
    plt.xlim(0,None)
    plt.ylim(0,None)
    
    #We first calculate the Hf
    try:
        aux = 100
        p_opt_Hf, p_cov_Hf = optimize.curve_fit(linfunc, x[:aux], y[:aux],
                                                    p0=[1,1], #P0 valores similares a los que quiero, sino parte de 1.
                                                    maxfev = 10000) #maxfev, The maximum number of calls to the function.
        func_Hf = linfunc(data["Position(mm)"], *p_opt_Hf)
        
        plt.plot(data["Position(mm)"],func_Hf,color="Red",linestyle="--",alpha=0.5)
        
        Hf2 = -p_opt_Hf[1]/p_opt_Hf[0]
        Hf2_input = Hf2
    except (RuntimeError, ValueError, TypeError) as error:
        print(f"No se pudo calcular Hf para {name}: {error}. Se omite.")
        plt.close()
        continue
        
    #Now we try to get the fit
    try:
        m = 2.5
        p_opt, p_cov = optimize.curve_fit(powfunc, x, y,
                                                    p0=[p_opt_Hf[0]*10, Hf2/1.5], #P0 valores similares a los que quiero, sino parte de 1.
                                                    maxfev = 10000)
        func = powfunc(x, *p_opt)
        
        plt.plot(x,func,color="Red")
    
        residuals = y - func
        ss_res = np.sum(residuals**2)
        ss_tot = np.sum((y-np.mean(y))**2)
        r_squared = 1 - (ss_res / ss_tot)

        if not np.isfinite(r_squared):
            print(f"El ajuste de descarga para {folder}/{name_label} genero R2 no valido. Se omite.")
            plt.close()
            continue
        
        plt.title(folder + " - " + name_label + " R2: " + str(round(r_squared,4)))
        
    #If does not work, we continue
    except (RuntimeError, ValueError, TypeError, FloatingPointError) as error:
        print(f"No se pudo ajustar la descarga para {folder}/{name_label}: {error}. Se omite.")
        plt.close()
        continue
    
    plt.xlabel("Position [mm]")
    plt.ylabel("Force [N]")
    plt.show()
    
    #Stiffness by definition (the slope)
    S1 = p_opt_Hf[0]
    
    #Stiffness by paper
    S2 = p_opt[0]*m*(x.max()-p_opt[1])**(m-1)

    if not np.isfinite(S2) or S2 <= 0:
        print(f"Rigidez no valida para {folder}/{name_label}. Se omite.")
        plt.close()
        continue
    
    S = S2
    #Contact depth
    h_c = x.max()-0.75*(y.max()/S)  #Trabaja con los valores del código
    
    #Contact area
    #radius = 3.175  #radius indenter
    A_c = np.pi*(2*radius*h_c-h_c**2)

    if not np.isfinite(A_c) or A_c <= 0:
        print(f"Area de contacto no valida para {folder}/{name_label}. Se omite.")
        plt.close()
        continue
    
    #Reduced modulus
    beta = 1.012 #Correction because of the shape. Spheric = 1
    beta = 1
    E_r = (np.sqrt(np.pi/A_c))*(S/2*beta)
    
    #Indentation modulus
    E_op = (1-poissons**2)*E_r

    if not np.isfinite(E_op):
        print(f"Modulo no valido para {folder}/{name_label}. Se omite.")
        plt.close()
        continue
    
    #Now we save everything in all_data Data Frame.
    data_test = np.array([data["Folder"].iloc[0]])
    data_test = np.vstack((data_test, [data["Name"].iloc[0]]))
    data_test = np.vstack((data_test, [data["Rep"].iloc[0]]))
    data_test = np.vstack((data_test, [S2]))
    data_test = np.vstack((data_test, [S1]))
    data_test = np.vstack((data_test, [Hf2]))
    data_test = np.vstack((data_test, [p_opt[0]]))
    data_test = np.vstack((data_test, [p_opt[1]]))
    data_test = np.vstack((data_test, [m]))
    data_test = np.vstack((data_test, [r_squared]))
    data_test = np.vstack((data_test, [x.max()]))
    data_test = np.vstack((data_test, [y.max()]))
    data_test = np.vstack((data_test, [A_c]))
    data_test = np.vstack((data_test, [y.max()/A_c]))
    data_test = np.vstack((data_test, [E_op]))
    data_test = data_test.T
    
    arr3 = pd.DataFrame(data_test, columns=['Folder','Name file','Rep','Stiffness by ecuation','Stiffness by slope','hf_lin','alpha','hf','m','R^2','h_max','Max force','Contact area','Hardness','E_op'])
    
    all_data = pd.concat([all_data, arr3], ignore_index=True)
    
if all_data.empty:
    raise ValueError("No se pudo procesar ningun ensayo. Revisa que exista una curva de descarga valida.")

for column in all_data.columns:
    if column not in ("Folder", "Name file"):
        all_data[column] = pd.to_numeric(all_data[column], errors="coerce")
all_data["E_op"] = all_data["E_op"].apply(pd.to_numeric, errors='coerce')

#%% Save the data

all_data.to_csv(script_dir / "all_data.csv", index=False)

#%% Get the data for ploting

#all_data = pd.read_csv("all_data.csv")


#%%EMod
#all_data = all_data.sort_values(by=["Name"])

#import seaborn as sns

#fig = plt.figure(figsize=(5,4), dpi=300)
#graph_data = all_data
#sns.boxplot(data=graph_data,x="Rep",y="E_op",notch=True)
#plt.ylabel("App. EMod [MPa]")
#plt.xlabel(" ")
#plt.title(" ")
#plt.show()

#%% Max Force [gf]

#fig = plt.figure(figsize=(5,4), dpi=300)
#graph_data = all_data
#sns.boxplot(data=graph_data,x="Rep",y="Hardness",notch=True)
#plt.ylabel("Maximum Force [MPa]")
#plt.xlabel(" ")
#plt.title(" ")
#plt.ylim(0,None)
#plt.show()

#%% Stiffnes

#fig = plt.figure(figsize=(5,4), dpi=300)
#graph_data = all_data
#sns.boxplot(data=graph_data,x="Rep",y="S",notch=True)
#plt.ylabel("Stiffnes [N/mm]")
#plt.xlabel(" ")
#plt.title(" ")
#plt.show()

#%%Hardness

#fig = plt.figure(figsize=(5,4), dpi=300)
#sns.boxplot(data=graph_data,x="Rep",y="Hardness",notch=True)
#plt.ylabel("Hardness -[MPa]-")
#plt.xlabel(" ")
#plt.title(" ")
#plt.show()
#plt.show()
