/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.ml.rest;

import static org.opensearch.ml.common.CommonValue.ML_FINE_TUNE_TASK_INDEX;
import static org.opensearch.ml.plugin.MachineLearningPlugin.ML_BASE_URI;

import org.opensearch.ml.common.finetune.MLFineTuneTask;
import org.opensearch.ml.common.settings.MLFeatureEnabledSetting;
import org.opensearch.ml.common.transport.finetune.MLFineTuneTaskSearchAction;

import com.google.common.collect.ImmutableList;

public class RestMLSearchFineTuneTaskAction extends AbstractMLSearchAction<MLFineTuneTask> {
    private static final String ML_SEARCH_FINE_TUNE_TASK_ACTION = "ml_search_fine_tune_task_action";
    private static final String SEARCH_FINE_TUNE_TASK_PATH = ML_BASE_URI + "/fine_tune/tasks/_search";

    public RestMLSearchFineTuneTaskAction(MLFeatureEnabledSetting mlFeatureEnabledSetting) {
        super(
            ImmutableList.of(SEARCH_FINE_TUNE_TASK_PATH),
            ML_FINE_TUNE_TASK_INDEX,
            MLFineTuneTask.class,
            MLFineTuneTaskSearchAction.INSTANCE,
            mlFeatureEnabledSetting
        );
    }

    @Override
    public String getName() {
        return ML_SEARCH_FINE_TUNE_TASK_ACTION;
    }
}
