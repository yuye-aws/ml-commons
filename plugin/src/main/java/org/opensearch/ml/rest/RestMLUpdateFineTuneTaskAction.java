/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.ml.rest;

import static org.opensearch.core.xcontent.XContentParserUtils.ensureExpectedToken;
import static org.opensearch.ml.plugin.MachineLearningPlugin.ML_BASE_URI;
import static org.opensearch.ml.utils.RestActionUtils.PARAMETER_TASK_ID;
import static org.opensearch.ml.utils.TenantAwareHelper.getTenantID;

import java.io.IOException;
import java.util.List;
import java.util.Locale;

import org.opensearch.OpenSearchParseException;
import org.opensearch.core.xcontent.XContentParser;
import org.opensearch.ml.common.settings.MLFeatureEnabledSetting;
import org.opensearch.ml.common.transport.finetune.MLFineTuneTaskUpdateAction;
import org.opensearch.ml.common.transport.finetune.MLFineTuneTaskUpdateRequest;
import org.opensearch.rest.BaseRestHandler;
import org.opensearch.rest.RestRequest;
import org.opensearch.rest.action.RestToXContentListener;
import org.opensearch.transport.client.node.NodeClient;

import com.google.common.collect.ImmutableList;

public class RestMLUpdateFineTuneTaskAction extends BaseRestHandler {
    private static final String ML_UPDATE_FINE_TUNE_TASK_ACTION = "ml_update_fine_tune_task_action";

    private final MLFeatureEnabledSetting mlFeatureEnabledSetting;

    public RestMLUpdateFineTuneTaskAction(MLFeatureEnabledSetting mlFeatureEnabledSetting) {
        this.mlFeatureEnabledSetting = mlFeatureEnabledSetting;
    }

    @Override
    public String getName() {
        return ML_UPDATE_FINE_TUNE_TASK_ACTION;
    }

    @Override
    public List<Route> routes() {
        return ImmutableList
            .of(new Route(RestRequest.Method.POST, String.format(Locale.ROOT, "%s/fine_tune/tasks/{%s}", ML_BASE_URI, PARAMETER_TASK_ID)));
    }

    @Override
    protected RestChannelConsumer prepareRequest(RestRequest request, NodeClient client) throws IOException {
        MLFineTuneTaskUpdateRequest updateRequest = getRequest(request);
        return restChannel -> client.execute(MLFineTuneTaskUpdateAction.INSTANCE, updateRequest, new RestToXContentListener<>(restChannel));
    }

    private MLFineTuneTaskUpdateRequest getRequest(RestRequest request) throws IOException {
        if (!request.hasContent()) {
            throw new OpenSearchParseException("Failed to update fine tune task: Request body is empty");
        }

        String taskId = request.param(PARAMETER_TASK_ID);
        if (taskId == null || taskId.isEmpty()) {
            throw new OpenSearchParseException("Failed to update fine tune task: id parameter is required");
        }
        String tenantId = getTenantID(mlFeatureEnabledSetting.isMultiTenancyEnabled(), request);

        try {
            XContentParser parser = request.contentParser();
            ensureExpectedToken(XContentParser.Token.START_OBJECT, parser.nextToken(), parser);
            return MLFineTuneTaskUpdateRequest.parse(parser, taskId, tenantId);
        } catch (IllegalStateException illegalStateException) {
            throw new OpenSearchParseException(illegalStateException.getMessage());
        }
    }
}
