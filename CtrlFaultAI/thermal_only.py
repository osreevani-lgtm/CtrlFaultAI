"""Independent thermal-image baseline; never fabricate signal/image pairings."""
import argparse,json
from pathlib import Path
import pandas as pd,numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from ctrlfaultai.data import thermal_features,LABELS
from ctrlfaultai.train import metrics
p=argparse.ArgumentParser(); p.add_argument('manifest'); p.add_argument('--output',default='thermal_metrics.json'); a=p.parse_args(); path=Path(a.manifest); df=pd.read_csv(path); assert not df.group.duplicated().any(),'One independent image per group required'; x=np.stack([thermal_features(path.parent/i) for i in df.path]); y=np.array([LABELS.index(str(i)) if str(i) in LABELS else int(i) for i in df.label]); tr,rest=train_test_split(np.arange(len(y)),test_size=.3,stratify=y,random_state=42); va,te=train_test_split(rest,test_size=.5,stratify=y[rest],random_state=42); m=RandomForestClassifier(n_estimators=100,random_state=42).fit(x[tr],y[tr]); pr=np.zeros((len(te),6)); pr[:,m.classes_]=m.predict_proba(x[te]); Path(a.output).write_text(json.dumps(metrics(y[te],pr),indent=2))
