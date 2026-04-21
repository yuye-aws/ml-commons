/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.ml.rest;

import static org.opensearch.core.xcontent.XContentParserUtils.ensureExpectedToken;
import static org.opensearch.ml.plugin.MachineLearningPlugin.ML_BASE_URI;
import static org.opensearch.ml.utils.TenantAwareHelper.getTenantID;

import java.io.IOException;
import java.util.List;
import java.util.Locale;

import org.opensearch.OpenSearchParseException;
import org.opensearch.core.xcontent.XContentParser;
import org.opensearch.ml.common.settings.MLFeatureEnabledSetting;
import org.opensearch.ml.common.transport.finetune.MLFineTuneTaskCreateAction;
import org.opensearch.ml.common.transport.finetune.MLFineTuneTaskCreateRequest;
import org.opensearch.rest.BaseRestHandler;
import org.opensearch.rest.RestRequest;
import org.opensearch.rest.action.RestToXContentListener;
import org.opensearch.transport.client.node.NodeClient;

import com.google.common.collect.ImmutableList;

public class RestMLCreateFineTuneTaskAction extends BaseRestHandler {
    private static final String ML_CREATE_FINE_TUNE_TASK_ACTION = "ml_create_fine_tune_task_action";

    private final MLFeatureEnabledSetting mlFeatureEnabledSetting;

    public RestMLCreateFineTuneTaskAction(MLFeatureEnabledSetting mlFeatureEnabledSetting) {
        this.mlFeatureEnabledSetting = mlFeatureEnabledSetting;
    }

    @Override
    public String getName() {
        return ML_CREATE_FINE_TUNE_TASK_ACTION;
    }

    @Override
    public List<Route> routes() {
        return ImmutableList.of(new Route(RestRequest.Method.POST, String.format(Locale.ROOT, "%s/fine_tune/tasks", ML_BASE_URI)));
    }

    @Override
    protected RestChannelConsumer prepareRequest(RestRequest request, NodeClient client) throws IOException {
        MLFineTuneTaskCreateRequest createRequest = getRequest(request);
        return restChannel -> client.execute(MLFineTuneTaskCreateAction.INSTANCE, createRequest, new RestToXContentListener<>(restChannel));
    }

    private MLFineTuneTaskCreateRequest getRequest(RestRequest request) throws IOException {
        if (!request.hasContent()) {
            throw new OpenSearchParseException("Failed to create fine tune task: Request body is empty");
        }

        String tenantId = getTenantID(mlFeatureEnabledSetting.isMultiTenancyEnabled(), request);

        try {
            XContentParser parser = request.contentParser();
            ensureExpectedToken(XContentParser.Token.START_OBJECT, parser.nextToken(), parser);
            return MLFineTuneTaskCreateRequest.parse(parser, tenantId);
        } catch (IllegalStateException illegalStateException) {
            throw new OpenSearchParseException(illegalStateException.getMessage());
        }
    }
}
