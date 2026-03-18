import os
import subprocess
import sys

# Ruta a la carpeta de datos
DATA_DIR = "/home/servercoins/Desktop/lpr_cacero/dataset/pruebas_auto_etiquetado"
WORKSPACE = "mates-workspace"
PROJECT = "lprcacero"

def run_command(cmd):
    print(f"Ejecutando: {cmd}")
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        print(f"Error ejecutando: {cmd}")
        sys.exit(1)

def main():
    # Instalar roboflow si no está instalado
    try:
        import roboflow
    except ImportError:
        run_command("pip install roboflow")

    # Autenticación (solo si no has hecho login antes)
    print("Si no has hecho login en roboflow, hazlo ahora:")
    run_command("roboflow login")

    # Subir datos
    cmd = f"roboflow import -w {WORKSPACE} -p {PROJECT} {DATA_DIR}"
    run_command(cmd)
    print("¡Subida completada!")

if __name__ == "__main__":
    main()
