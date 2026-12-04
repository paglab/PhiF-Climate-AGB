"""Predict original-unit AGB using model configuration.

python predict.py --config models/NODE/PhiF+GDD+CP/config.yml --input features.csv --output predictions.csv
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

def build_network(config):
    from omegaconf import OmegaConf
    from pytorch_tabular.models import GANDALFModel,NODEModel,GANDALFConfig,NodeConfig
    classes={'GANDALF':(GANDALFConfig,GANDALFModel),'NODE':(NodeConfig,NODEModel)}
    config_cls,model_cls=classes[config['model_name']]
    # configuration, Trainer, dataset, loss object, or optimizer is loaded.
    model_config=OmegaConf.structured(config_cls(**config['model_params']))
    inferred=OmegaConf.create(dict(categorical_dim=0,continuous_dim=len(config['input']['columns']),output_dim=1,
        output_cardinality=None,categorical_cardinality=[],embedded_cat_dim=0,embedding_dims=[]))
    return model_cls(config=model_config,inferred_config=inferred).cpu().eval()

def tree_forward(tree_model,values):
    dtype=np.float32 if tree_model['model_type']=='XGBoost' else np.float64
    values=values.astype(dtype,copy=False)
    result=np.full(len(values),tree_model['base_score'],dtype=dtype)
    for tree in tree_model['trees']:
        leaf_values=np.empty(len(values),dtype=dtype)
        def visit(node,rows):
            if not len(rows):return
            if 'leaf' in node:
                leaf_values[rows]=node['leaf'];return
            threshold=dtype(node['threshold'])
            column=values[rows,node['feature']]
            take_left=column<threshold if node['operator']=='lt' else column<=threshold
            visit(node['left'],rows[take_left]);visit(node['right'],rows[~take_left])
        visit(tree,np.arange(len(values)))
        result+=leaf_values
    return result

def predict(config_path,data,batch_size=128):
    config_path=Path(config_path).resolve()
    config=yaml.safe_load(config_path.read_text(encoding='utf-8'))
    if not config.get('prediction_ready',False):
        raise ValueError('This model has parameters only; trained tree weights have not been supplied.')
    if batch_size<1:raise ValueError('batch_size must be positive')
    columns=config['input']['columns']
    missing=[c for c in columns if c not in data]
    if missing:raise ValueError('Missing prepared features: '+', '.join(missing))
    values=data.loc[:,columns].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError('Input features must be finite numbers without missing values.')
    if config['model_name'] in ['XGBoost','LightGBM']:
        tree_model=json.loads((config_path.parent/config['weights']).read_text(encoding='utf-8'))
        standardized=tree_forward(tree_model,values)
    else:
        import torch
        from safetensors.torch import load_file
        scaler=config['input']['standardization']
        continuous=((values-np.asarray(scaler['mean'],dtype=np.float64))/np.asarray(scaler['scale'],dtype=np.float64)).astype(np.float32)
        model=build_network(config)
        tensors=load_file(str(config_path.parent/config['weights']),device='cpu')
        model.load_state_dict(tensors,strict=True)
        outputs=[]
        with torch.inference_mode():
            for start in range(0,len(continuous),batch_size):
                batch=torch.from_numpy(continuous[start:start+batch_size])
                raw=model({'continuous':batch,'categorical':torch.empty((len(batch),0),dtype=torch.long)})
                outputs.append(raw['logits'].cpu().numpy().reshape(-1))
        standardized=np.concatenate(outputs) if outputs else np.empty((0,),dtype=np.float32)
    target=config['target_standardization']
    # Preserve the backend's prediction dtype and inverse_transform order.
    dtype=standardized.dtype
    agb=(standardized.astype(np.float64)*float(target['scale'])).astype(dtype)
    agb=(agb.astype(np.float64)+float(target['mean'])).astype(dtype)
    return pd.DataFrame({'AGB_prediction':agb},index=data.index)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True,type=Path)
    parser.add_argument('--input',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    prediction=predict(args.config,pd.read_csv(args.input,encoding='utf-8-sig'))
    prediction.to_csv(args.output,index=False,encoding='utf-8-sig')

if __name__=='__main__':main()
