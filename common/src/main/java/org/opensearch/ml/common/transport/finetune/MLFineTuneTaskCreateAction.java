/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.ml.common.transport.finetune;

import org.opensearch.action.ActionType;

public class MLFineTuneTaskCreateAction extends ActionType<MLFineTuneTaskCreateResponse> {
    public static final MLFineTuneTaskCreateAction INSTANCE = new MLFineTuneTaskCreateAction();
    public static final String NAME = "cluster:admin/opensearch/ml/fine_tune_tasks/create";

    private MLFineTuneTaskCreateAction() {
        super(NAME, MLFineTuneTaskCreateResponse::new);
    }
}
