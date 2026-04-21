/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.ml.common.transport.finetune;

import org.opensearch.action.ActionType;
import org.opensearch.action.search.SearchResponse;

public class MLFineTuneTaskSearchAction extends ActionType<SearchResponse> {
    public static final String NAME = "cluster:admin/opensearch/ml/fine_tune_tasks/search";
    public static final MLFineTuneTaskSearchAction INSTANCE = new MLFineTuneTaskSearchAction();

    private MLFineTuneTaskSearchAction() {
        super(NAME, SearchResponse::new);
    }
}
