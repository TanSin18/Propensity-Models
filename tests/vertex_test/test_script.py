def trainer(segment, gcs_path, timestamp, bucket="ai-ml-vertex-d01"):
    from proptrainer import model
    from sklearn.model_selection import train_test_split
    from sklearn.utils import compute_class_weight
    from sklearn.metrics import roc_curve, confusion_matrix, roc_auc_score
    import pandas as pd
    import numpy as np
    import logging
    
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    
    if segment in [115, 116]:
        seg_condition = f""" WHERE em_segment = {segment}
        AND BBB_R_2Y IS NOT NULL"""
    elif segment == 0:
        seg_condition = f""" WHERE em_segment IN (115, 116)
        AND BBB_R_2Y IS NULL"""
    else:
        seg_condition = f" WHERE em_segment = {segment}"
        
    date_filter = " AND IN_HOME_DT > DATE'2021-01-01'"
    
    table_id = "dw-bq-data-d00.SANDBOX_ANALYTICS.dm_pc_tiny_data"
    
    query = f"""
    SELECT 
    *
    FROM {table_id}{seg_condition}{date_filter}
    """
    
    # hyperparameters should be passed from hypertuning_job
    max_depth = 3
    min_child_weight = 5
    max_delta_step = 0.5
    learning_rate = 0.25
    reg_lambda = 0.15
    reg_alpha = 0.275
    gamma = 0.005
    rounds = 20
    test_size = 0.2
    random_state = 777

    kwargs = {
        "max_depth": max_depth,
        "min_child_weight": min_child_weight,
        "max_delta_step": max_delta_step,
        "learning_rate": learning_rate,
        "reg_lambda": reg_lambda,
        "reg_alpha": reg_alpha,
        "gamma": gamma
    }

    logging.info("Loading data from source...")
    data = model.get_data_from_bq(query) # also preprocesses
    X, y = model.input_fn(segment, data)    

    X_train, X_test, y_train, y_test = train_test_split(X,
                                                        y,
                                                        test_size=test_size,
                                                        random_state=random_state)

    logging.info("Scaling features...")
    X_train, X_test, scaler = model.scale_inputs(X_train, X_test)
    estimator = model.get_estimator(y_train, **kwargs)

    # train model
    logging.info("Training model...")
    estimator.fit(X_train,
                  y_train,
                  early_stopping_rounds=rounds,
                  eval_set=[(X_train, y_train), (X_test, y_test)],
                  eval_metric='auc',
                  verbose=False)

    logging.info(f"Best iteration: {estimator.best_iteration}")

    train_p, test_p = estimator.predict_proba(
        X_train)[:, 1], estimator.predict_proba(X_test)[:, 1]

    train_score = roc_auc_score(y_train, train_p)
    logging.info(f"Training score: {train_score}")

    test_score = roc_auc_score(y_test, test_p)
    logging.info(f"Test score: {test_score}")
    
    model.save_model(segment,
                     estimator,
                     scaler,
                     gcs_path,
                     bucket,
                     timestamp)