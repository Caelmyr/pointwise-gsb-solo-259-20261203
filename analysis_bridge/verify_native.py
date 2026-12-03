import sys
sys.path.insert(0,'/workspace/analysis_bridge')
sys.path.insert(0,'/tmp/ohm-wheels')
import numpy as np
from common import *
from ohmsection.fem import ElectrodeModel
from ohmsection.topology import Chamber

arc=load_archive('horizontal-original')
chamber=Chamber.from_archive(arc)
native=ElectrodeModel(chamber)
z_contact=iq(arc.arrays['contact_iq'][0])
gamma=np.full(chamber.size,1.0)
native_pot=native.create(gamma,z_contact)
bm=BridgeModel(arc, bridge_g=0.0)  # bridge removed
pairs=field00_pairs(arc)
drive=mixed_drive(37.0)
a=native_pot.transfers(drive,pairs)
b=bm.transfers(drive,pairs)
print('native vs no-bridge model max |diff|:', np.abs(a-b).max())
bm125=BridgeModel(arc)
c=bm125.transfers(drive,pairs)
print('bridge 1.25 S changes transfers, max |delta|:', np.abs(c-b).max())
# matrix symmetry check
M=bm125.matrix()
print('matrix hermitian?', np.abs((M-M.T).toarray()).max()<1e-12)
# current conservation incl. bridge: KCL at bridge nodes
sol=bm125.solve_nodes(drive)
resid=M@sol
rhs=np.zeros_like(sol); rhs[bm125.n:bm125.n+bm125.e]=drive
print('KCL residual max:', np.abs(resid-rhs).max())
# bridge current equals G*dV sign check
dv=bm125.bridge_voltage(sol)
print('G*dV =',1.25*dv)
# verify node balance: sheet current leaving node + bridge current = 0 at internal nodes
n0,n1=bm125.bridge_nodes
Mnosheet=bm125.matrix(gamma)
# strip bridge contribution: rows at bridge nodes
row0=Mnosheet.getrow(n0).toarray().ravel(); row1=Mnosheet.getrow(n1).toarray().ravel()
# internal KCL residual (excluding added bridge entries)
print('node',n0,'equilibrium incl bridge, |resid|:',abs(resid[n0]))
