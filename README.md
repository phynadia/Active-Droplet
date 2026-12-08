Source code for 2D-CHNS-CUDA

Author: Nadia Bihari Padhan (nadia_bihari.padhan@tu-dresden.de).

Institute: Institute of Scientific Computing, TU Dresden, Germany.

DNSs of coupled Cahn-Hilliard-Navier-Stokes equations using pseudospectral method.

cite at "Activity-induced droplet propulsion and multifractality, Nadia Bihari Padhan and Rahul Pandit, Phys. Rev. Research (Letter), 5, L032013 (2023)".

main program: main.cu, 
parameters and global variables: global.h 

Time integration: etdRK-2 method (etd_rk2.cu).

The program involves calculations for coupled Cahn-Hilliard-Navier-Stokes equations for two scalar phase-fields $\phi$ and $\psi$, which are coupled to the velocity field $u$ via Navier-Stokes equations.

The program uses cuFFT library provided by NVIDIA GPU machines.

The Makefile contains the links to all the source files and the whole program can be simply compiled using the command "makefile" in the terminal.
