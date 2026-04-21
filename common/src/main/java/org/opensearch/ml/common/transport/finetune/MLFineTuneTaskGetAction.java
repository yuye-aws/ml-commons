/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.ml.common.transport.finetune;

import org.opensearch.action.ActionType;

public class MLFineTuneTaskGetAction extends ActionType<MLFineTuneTaskGetResponse> {
    public static final MLFineTuneTaskGetAction INSTANCE = new MLFineTuneTaskGetAction();
    public static final String NAME = "cluster:admin/opensearch/ml/fine_tune_tasks/get";

    private MLFineTuneTaskGetAction() {
        super(NAME, MLFineTuneTaskGetResponse::new);
    }
}
