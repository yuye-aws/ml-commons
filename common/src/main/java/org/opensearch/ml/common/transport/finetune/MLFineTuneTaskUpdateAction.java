/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.ml.common.transport.finetune;

import org.opensearch.action.ActionType;
import org.opensearch.action.update.UpdateResponse;

public class MLFineTuneTaskUpdateAction extends ActionType<UpdateResponse> {
    public static final MLFineTuneTaskUpdateAction INSTANCE = new MLFineTuneTaskUpdateAction();
    public static final String NAME = "cluster:admin/opensearch/ml/fine_tune_tasks/update";

    private MLFineTuneTaskUpdateAction() {
        super(NAME, UpdateResponse::new);
    }
}
