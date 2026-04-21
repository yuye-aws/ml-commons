/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.ml.rest;

import static org.opensearch.ml.plugin.MachineLearningPlugin.ML_BASE_URI;
import static org.opensearch.ml.utils.RestActionUtils.PARAMETER_TASK_ID;
import static org.opensearch.ml.utils.RestActionUtils.getParameterId;
import static org.opensearch.ml.utils.TenantAwareHelper.getTenantID;

import java.io.IOException;
import java.util.List;
import java.util.Locale;

import org.opensearch.ml.common.settings.MLFeatureEnabledSetting;
import org.opensearch.ml.common.transport.finetune.MLFineTuneTaskGetAction;
import org.opensearch.ml.common.transport.finetune.MLFineTuneTaskGetRequest;
import org.opensearch.rest.BaseRestHandler;
import org.opensearch.rest.RestRequest;
import org.opensearch.rest.action.RestToXContentListener;
import org.opensearch.transport.client.node.NodeClient;

import com.google.common.collect.ImmutableList;

public class RestMLGetFineTuneTaskAction extends BaseRestHandler {
    private static final String ML_GET_FINE_TUNE_TASK_ACTION = "ml_get_fine_tune_task_action";

    private final MLFeatureEnabledSetting mlFeatureEnabledSetting;

    public RestMLGetFineTuneTaskAction(MLFeatureEnabledSetting mlFeatureEnabledSetting) {
        this.mlFeatureEnabledSetting = mlFeatureEnabledSetting;
    }

    @Override
    public String getName() {
        return ML_GET_FINE_TUNE_TASK_ACTION;
    }

    @Override
    public List<Route> routes() {
        return ImmutableList
            .of(new Route(RestRequest.Method.GET, String.format(Locale.ROOT, "%s/fine_tune/tasks/{%s}", ML_BASE_URI, PARAMETER_TASK_ID)));
    }

    @Override
    public RestChannelConsumer prepareRequest(RestRequest request, NodeClient client) throws IOException {
        String tenantId = getTenantID(mlFeatureEnabledSetting.isMultiTenancyEnabled(), request);
        String taskId = getParameterId(request, PARAMETER_TASK_ID);
        MLFineTuneTaskGetRequest getRequest = new MLFineTuneTaskGetRequest(taskId, tenantId);
        return channel -> client.execute(MLFineTuneTaskGetAction.INSTANCE, getRequest, new RestToXContentListener<>(channel));
    }
}
