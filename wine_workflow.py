from pathlib import Path
import json, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, KFold, GridSearchCV, learning_curve, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge, Lasso
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data' / 'winequality-red.csv'
OUT = ROOT
FIG = OUT / 'figures'
SEED = 42


def load_data():
    return pd.read_csv(DATA, sep=';')


def make_pipeline(estimator, scale=False):
    steps = [('imputer', SimpleImputer(strategy='median'))]
    if scale:
        steps.append(('scale', StandardScaler()))
    steps.append(('model', estimator))
    return Pipeline(steps)


def run_all():
    warnings.filterwarnings('ignore', category=UserWarning)
    OUT.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    df = load_data()
    raw_rows = len(df)
    duplicate_rows = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    target = 'quality'
    X, y = df.drop(columns=target), df[target]
    # Hold out the test set once; validation drives final family selection.
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=.20, random_state=SEED)
    X_train, X_val, y_train, y_val = train_test_split(X_dev, y_dev, test_size=.25, random_state=SEED)
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    # Exploratory plots
    fig, ax = plt.subplots(figsize=(7, 4)); y.value_counts().sort_index().plot(kind='bar', ax=ax, color='#4d7c6f')
    ax.set(title='Red wine expert quality scores', xlabel='Quality score', ylabel='Number of samples'); fig.tight_layout(); fig.savefig(FIG/'target_distribution.png', dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 6)); corr=df.corr(numeric_only=True); im=ax.imshow(corr, cmap='coolwarm', vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)), corr.columns, rotation=90); ax.set_yticks(range(len(corr.columns)), corr.columns); fig.colorbar(im, ax=ax, label='Pearson correlation'); ax.set_title('Feature and target correlation'); fig.tight_layout(); fig.savefig(FIG/'correlation_heatmap.png', dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4)); ax.scatter(df['alcohol'], y, alpha=.25, s=14, color='#4d7c6f'); ax.set(xlabel='Alcohol (% by volume)', ylabel='Expert quality score', title='Alcohol and observed quality'); fig.tight_layout(); fig.savefig(FIG/'alcohol_quality.png', dpi=160); plt.close(fig)

    missing = int(df.isna().sum().sum())
    # training-only CV search; all pipelines impute; scaling where distance/margin based.
    specs = {
        'Ridge': (make_pipeline(Ridge(), True), {'model__alpha':[.01,.1,1,10,100]}),
        'Lasso': (make_pipeline(Lasso(max_iter=20000, random_state=SEED), True), {'model__alpha':[.001,.01,.1,1,10]}),
        'KNN': (make_pipeline(KNeighborsRegressor(), True), {'model__n_neighbors':[5,10,20,35], 'model__weights':['uniform','distance'], 'model__p':[1,2]}),
        'SVR-RBF': (make_pipeline(SVR(kernel='rbf'), True), {'model__C':[1,10,100], 'model__epsilon':[.1,.3,.5], 'model__gamma':['scale','auto']}),
        'Random Forest': (make_pipeline(RandomForestRegressor(random_state=SEED, n_jobs=-1)), {'model__n_estimators':[200], 'model__max_depth':[None,8,16], 'model__min_samples_leaf':[1,3,5], 'model__max_features':[.7,1.0]}),
    }
    baseline_pipe = make_pipeline(DummyRegressor(strategy='median'))
    baseline_cv = -cross_val_score(baseline_pipe, X_train, y_train, scoring='neg_mean_absolute_error', cv=cv, n_jobs=-1)
    baseline = baseline_pipe.fit(X_train,y_train)
    results=[]; fitted={}
    for name,(pipe,grid) in specs.items():
        search=GridSearchCV(pipe,grid,scoring='neg_mean_absolute_error',cv=cv,n_jobs=-1,return_train_score=True)
        search.fit(X_train,y_train); fitted[name]=search.best_estimator_
        pred=search.predict(X_val)
        results.append({'model':name,'cv_mae_mean':float(-search.best_score_),'cv_mae_std':float(search.cv_results_['std_test_score'][search.best_index_]),'val_mae':float(mean_absolute_error(y_val,pred)),'val_rmse':float(mean_squared_error(y_val,pred)**.5),'val_r2':float(r2_score(y_val,pred)),'best_params':search.best_params_})
    baseline_pred=baseline.predict(X_val)
    results.insert(0,{'model':'Dummy median','cv_mae_mean':float(baseline_cv.mean()),'cv_mae_std':float(baseline_cv.std()),'val_mae':float(mean_absolute_error(y_val,baseline_pred)),'val_rmse':float(mean_squared_error(y_val,baseline_pred)**.5),'val_r2':float(r2_score(y_val,baseline_pred)),'best_params':{}})
    best= min(results[1:],key=lambda r:r['val_mae']); chosen=best['model']; val_model=fitted[chosen]
    # Validation-set interpretation and errors, before final test evaluation.
    pi=permutation_importance(val_model,X_val,y_val,n_repeats=20,random_state=SEED,scoring='neg_mean_absolute_error',n_jobs=-1)
    imp=pd.DataFrame({'feature':X.columns,'importance_mean':pi.importances_mean,'importance_std':pi.importances_std}).sort_values('importance_mean',ascending=False)
    imp.to_csv(OUT/'permutation_importance.csv',index=False)
    val_pred=val_model.predict(X_val)
    errors=pd.DataFrame({'observed':y_val,'predicted':val_pred,'absolute_error':np.abs(y_val-val_pred)}).sort_values('absolute_error',ascending=False).head(10)
    errors.to_csv(OUT/'largest_validation_errors.csv',index=True,index_label='row_index')
    # Extension: Ridge/Lasso regularization paths using same CV folds; chosen alphas are not test-informed.
    alphas=np.logspace(-3,2,16); reg=[]
    for family, cls in [('Ridge',Ridge),('Lasso',Lasso)]:
        for a in alphas:
            pipe=make_pipeline(cls(alpha=float(a), **({'max_iter':20000,'random_state':SEED} if family=='Lasso' else {})), True)
            search=GridSearchCV(pipe,{},scoring='neg_mean_absolute_error',cv=cv,n_jobs=-1)
            search.fit(X_train,y_train)
            reg.append({'family':family,'alpha':float(a),'cv_mae':float(-search.best_score_),'coefficients':search.best_estimator_.named_steps['model'].coef_.tolist()})
    regdf=pd.DataFrame([{k:v for k,v in r.items() if k!='coefficients'} for r in reg])
    fig,ax=plt.subplots(figsize=(7,4))
    for family,g in regdf.groupby('family'): ax.plot(g.alpha,g.cv_mae,marker='o',label=family)
    ax.set_xscale('log'); ax.set(xlabel='Regularization strength (alpha)',ylabel='5-fold CV MAE',title='Regularization study'); ax.legend(); fig.tight_layout(); fig.savefig(FIG/'regularization_cv.png',dpi=160); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,family in zip(axes,['Ridge','Lasso']):
        sub=[r for r in reg if r['family']==family]
        coef=np.array([r['coefficients'] for r in sub])
        for j,col in enumerate(X.columns): ax.plot(alphas,coef[:,j],label=col)
        ax.set_xscale('log'); ax.set_title(f'{family} coefficient paths'); ax.set_xlabel('alpha'); ax.set_ylabel('standardized coefficient')
    axes[1].legend(bbox_to_anchor=(1.02,1),loc='upper left',fontsize=8); fig.tight_layout(); fig.savefig(FIG/'coefficient_paths.png',dpi=160,bbox_inches='tight'); plt.close(fig)
    # Learning curve based on train + validation only; test remains sealed.
    X_fit=pd.concat([X_train,X_val]); y_fit=pd.concat([y_train,y_val])
    sizes,train_scores,val_scores=learning_curve(fitted[chosen],X_fit,y_fit,cv=cv,train_sizes=np.linspace(.2,1,5),scoring='neg_mean_absolute_error',n_jobs=-1)
    fig,ax=plt.subplots(figsize=(7,4)); ax.plot(sizes,-train_scores.mean(1),marker='o',label='Training MAE'); ax.plot(sizes,-val_scores.mean(1),marker='o',label='CV MAE'); ax.fill_between(sizes,-val_scores.mean(1)-val_scores.std(1),-val_scores.mean(1)+val_scores.std(1),alpha=.15); ax.set(xlabel='Training examples',ylabel='MAE (lower is better)',title=f'Learning curve: {chosen}'); ax.legend(); fig.tight_layout(); fig.savefig(FIG/'learning_curve.png',dpi=160); plt.close(fig)
    # Final test is evaluated once, after selection. Refit selected pipeline on train + validation.
    final=fitted[chosen].fit(X_fit,y_fit); test_pred=final.predict(X_test)
    final_metrics={'chosen_model':chosen,'test_mae':float(mean_absolute_error(y_test,test_pred)),'test_rmse':float(mean_squared_error(y_test,test_pred)**.5),'test_r2':float(r2_score(y_test,test_pred))}
    out={'dataset':{'rows':len(df),'features':len(X.columns),'missing_cells':missing,'raw_rows':raw_rows,'exact_duplicate_rows_removed':duplicate_rows,'target_mean':float(y.mean()),'target_median':float(y.median()),'target_std':float(y.std()),'target_counts':{str(k):int(v) for k,v in y.value_counts().sort_index().items()}},'split':{'seed':SEED,'train':len(X_train),'validation':len(X_val),'test':len(X_test)},'models':results,'selected':best,'final_test':final_metrics,'feature_importance':imp.to_dict(orient='records'),'largest_validation_errors':errors.reset_index().to_dict(orient='records'),'regularization':reg}
    (OUT/'results.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
    print(json.dumps({'dataset':out['dataset'],'split':out['split'],'models':results,'final_test':final_metrics,'top_features':imp.head(5).to_dict(orient='records')},indent=2))
    return out

if __name__ == '__main__':
    run_all()




