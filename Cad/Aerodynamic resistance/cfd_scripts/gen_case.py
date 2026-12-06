# Writes the OpenFOAM v1912 case used for the drone drag study. Usage: python gen_case.py <case_dir>
# Needs ../drone.stl next to the case dir (made by build_stl.py). Run ./Allrun inside WSL Ubuntu.
# Force function objects crash in the Ubuntu openfoam 1912 package (sha1 IOstream error),
# so the solver runs with -noFunctionObjects and drag is integrated in render.py.
import os, sys
os.chdir(sys.argv[1])
H='''FoamFile { version 2.0; format ascii; class %s; object %s; }
'''
files = {}
U=15.0; k=1.5*(U*0.01)**2; om=k**0.5/(0.09**0.25*0.024)
files["system/controlDict"]=H%("dictionary","controlDict")+'''
application simpleFoam; startFrom latestTime; startTime 0; stopAt endTime; endTime 800; deltaT 1;
writeControl timeStep; writeInterval 100; purgeWrite 2; writeFormat binary; writePrecision 8; timeFormat general; runTimeModifiable true;
functions {
  forces { type forceCoeffs; libs ("libforces.so"); writeControl timeStep; writeInterval 1;
    patches (drone); rho rhoInf; rhoInf 1.225; CofR (-0.046 0.005 0.02); liftDir (0 1 0); dragDir (1 0 0); pitchAxis (0 0 1);
    magUInf 15; lRef 0.24; Aref 0.00506525; }
  forcesN { type forces; libs ("libforces.so"); writeControl timeStep; writeInterval 1; patches (drone); rho rhoInf; rhoInf 1.225; CofR (-0.046 0.005 0.02); }
}
'''
files["system/fvSchemes"]=H%("dictionary","fvSchemes")+'''
ddtSchemes { default steadyState; } gradSchemes { default Gauss linear; grad(U) cellLimited Gauss linear 1; }
divSchemes { default none; div(phi,U) bounded Gauss linearUpwindV grad(U); div(phi,k) bounded Gauss upwind; div(phi,omega) bounded Gauss upwind; div((nuEff*dev2(T(grad(U))))) Gauss linear; }
laplacianSchemes { default Gauss linear limited 0.5; } interpolationSchemes { default linear; } snGradSchemes { default limited 0.5; }
wallDist { method meshWave; }
'''
files["system/fvSolution"]=H%("dictionary","fvSolution")+'''
solvers { p { solver GAMG; smoother GaussSeidel; tolerance 1e-7; relTol 0.05; } "(U|k|omega)" { solver smoothSolver; smoother GaussSeidel; tolerance 1e-8; relTol 0.1; nSweeps 1; } }
SIMPLE { nNonOrthogonalCorrectors 1; consistent yes; residualControl { p 1e-4; U 1e-5; "(k|omega)" 1e-5; } }
relaxationFactors { equations { U 0.7; k 0.5; omega 0.5; } fields { p 0.3; } }
'''
files["system/blockMeshDict"]=H%("dictionary","blockMeshDict")+'''
scale 1;
vertices ( (-0.8 -0.6 -0.6) (2.0 -0.6 -0.6) (2.0 0.6 -0.6) (-0.8 0.6 -0.6) (-0.8 -0.6 0.6) (2.0 -0.6 0.6) (2.0 0.6 0.6) (-0.8 0.6 0.6) );
blocks ( hex (0 1 2 3 4 5 6 7) (70 30 30) simpleGrading (1 1 1) );
boundary ( inlet { type patch; faces ((0 4 7 3)); } outlet { type patch; faces ((1 2 6 5)); }
  sides { type patch; faces ((0 1 5 4) (3 7 6 2) (0 3 2 1) (4 5 6 7)); } );
'''
files["system/surfaceFeatureExtractDict"]=H%("dictionary","surfaceFeatureExtractDict")+'''
drone.stl { extractionMethod extractFromSurface; extractFromSurfaceCoeffs { includedAngle 150; } writeObj no; }
'''
files["system/snappyHexMeshDict"]=H%("dictionary","snappyHexMeshDict")+'''
castellatedMesh true; snap true; addLayers false;
geometry { drone.stl { type triSurfaceMesh; name drone; }
  near { type searchableBox; min (-0.30 -0.10 -0.20); max (0.25 0.12 0.26); }
  wake { type searchableBox; min (-0.35 -0.15 -0.25); max (0.9 0.17 0.31); } }
castellatedMeshControls { maxLocalCells 3000000; maxGlobalCells 6000000; minRefinementCells 10; maxLoadUnbalance 0.10; nCellsBetweenLevels 3;
  features ( { file "drone.eMesh"; level 5; } );
  refinementSurfaces { drone { level (4 5); patchInfo { type wall; } } }
  resolveFeatureAngle 30;
  refinementRegions { wake { mode inside; levels ((1E15 2)); } near { mode inside; levels ((1E15 3)); } }
  locationInMesh (1.5 0.41 0.43); allowFreeStandingZoneFaces true; }
snapControls { nSmoothPatch 3; tolerance 2.0; nSolveIter 50; nRelaxIter 5; nFeatureSnapIter 10; implicitFeatureSnap false; explicitFeatureSnap true; multiRegionFeatureSnap false; }
addLayersControls { relativeSizes true; layers {} expansionRatio 1.2; finalLayerThickness 0.5; minThickness 0.1; nGrow 0; featureAngle 60; nRelaxIter 3; nSmoothSurfaceNormals 1; nSmoothNormals 3; nSmoothThickness 10; maxFaceThicknessRatio 0.5; maxThicknessToMedialRatio 0.3; minMedialAxisAngle 90; nBufferCellsNoExtrude 0; nLayerIter 50; }
meshQualityControls { #includeEtc "caseDicts/mesh/generation/meshQualityDict.cfg" }
mergeTolerance 1e-6;
'''
files["system/decomposeParDict"]=H%("dictionary","decomposeParDict")+"numberOfSubdomains 12; method hierarchical; coeffs { n (4 3 1); }\n"
files["constant/transportProperties"]=H%("dictionary","transportProperties")+"transportModel Newtonian; nu 1.5e-05;\n"
files["constant/turbulenceProperties"]=H%("dictionary","turbulenceProperties")+"simulationType RAS; RAS { RASModel kOmegaSST; turbulence on; printCoeffs on; }\n"
fs = lambda cls,obj,dim,internal,inl,outl,sides,wall: H%(cls,obj)+f'''
dimensions {dim}; internalField uniform {internal};
boundaryField {{ inlet {{ {inl} }} outlet {{ {outl} }} sides {{ {sides} }} drone {{ {wall} }} }}
'''
files["0.orig/U"]=fs("volVectorField","U","[0 1 -1 0 0 0 0]","(15 0 0)","type fixedValue; value uniform (15 0 0);","type inletOutlet; inletValue uniform (0 0 0); value uniform (15 0 0);","type slip;","type noSlip;")
files["0.orig/p"]=fs("volScalarField","p","[0 2 -2 0 0 0 0]","0","type zeroGradient;","type fixedValue; value uniform 0;","type slip;","type zeroGradient;")
files["0.orig/k"]=fs("volScalarField","k","[0 2 -2 0 0 0 0]",f"{k:.6g}",f"type fixedValue; value uniform {k:.6g};",f"type inletOutlet; inletValue uniform {k:.6g}; value uniform {k:.6g};","type slip;",f"type kqRWallFunction; value uniform {k:.6g};")
files["0.orig/omega"]=fs("volScalarField","omega","[0 0 -1 0 0 0 0]",f"{om:.6g}",f"type fixedValue; value uniform {om:.6g};",f"type inletOutlet; inletValue uniform {om:.6g}; value uniform {om:.6g};","type slip;",f"type omegaWallFunction; value uniform {om:.6g};")
files["0.orig/nut"]=fs("volScalarField","nut","[0 2 -1 0 0 0 0]","0","type calculated; value uniform 0;","type calculated; value uniform 0;","type calculated; value uniform 0;","type nutkWallFunction; value uniform 0;")
files["Allrun"]='''#!/bin/bash
set -e
cd "$(dirname "$0")"
export FOAM_ETC=/usr/share/openfoam/etc WM_PROJECT_DIR=/usr/share/openfoam
blockMesh > log.blockMesh
surfaceFeatureExtract > log.sfe
decomposePar -force > log.decompose0
mpirun --oversubscribe -np 12 snappyHexMesh -overwrite -parallel > log.snappy 2>&1
reconstructParMesh -constant > log.reconMesh
rm -rf processor*
checkMesh > log.checkMesh || true
rm -rf 0 && cp -r 0.orig 0
decomposePar -force > log.decompose
mpirun --oversubscribe -np 12 simpleFoam -parallel -noFunctionObjects > log.simpleFoam 2>&1
reconstructPar -latestTime > log.reconstruct
echo DONE
'''
for f,c in files.items():
    d=os.path.dirname(f)
    if d: os.makedirs(d, exist_ok=True)
    open(f,"w",newline="\n").write(c)
os.makedirs("constant/triSurface", exist_ok=True)
import shutil; shutil.copy("../drone.stl","constant/triSurface/drone.stl")
print("ok", round(k,5), round(om,2))
