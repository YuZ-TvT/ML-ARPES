"""Mn refit with the wide E-k window (momentum -1.45..0.55), the configuration of the published
loss landscape (work_data/loss/Mn/model_4L_new_u=1.225_with_Ek_0.1_shift). Corrected energy axis."""
import sys, os, datetime
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import numpy as np, pandas as pd, tensorflow as tf
from tensorflow import keras
import common as C

model = keras.models.load_model(C.MODEL, custom_objects={'sin': tf.math.sin})
tx, ty, te, sizes, names = C.load_Mn(momentum_low=-1.45)
print('Mn_m145 data_size', [x.shape[0] for x in tx], flush=True)
m = C.optimize(tx, ty, te, model)
np.save(os.path.join(HERE, 'metrics_Mn_m145.npy'), m)
fin = m[-1]; ib = int(np.argmin(m[:, 0])); best = m[ib]
print(f'  final: loss={fin[0]:.5f} t1={fin[1]:.4f} t2/t1={fin[2]:.4f} u/t1={fin[3]:.4f}')
print(f'  min  : loss={best[0]:.5f} t1={best[1]:.4f} t2/t1={best[2]:.4f} u/t1={best[3]:.4f} (iter {ib})')
pd.DataFrame([dict(material='Mn', n_points=sum(x.shape[0] for x in tx), loss=fin[0], t1=fin[1], t2_over_t1=fin[2],
                   u_over_t1=fin[3], loss_min=best[0], t1_min=best[1], t2r_min=best[2], ur_min=best[3])]
             ).to_csv(os.path.join(HERE, 'fit_results_Mn_m145.csv'), index=False)
print('done')
