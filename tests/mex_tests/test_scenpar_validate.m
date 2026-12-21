% SPDX-License-Identifier: Apache-2.0
% Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
% Part of quadriga-lib — see LICENSE for terms.

function test_scenpar_validate
% MEX interface test for quadriga_lib.scenpar_validate.
% Scope: argument and output handling, struct conversion in both directions, defaults, error paths.
% The value checks are validated in the Catch2 suite (test_scenpar_validate.cpp).

%% Basic call: no input returns the default set
[ scenpar, lsp_xcorr, lsp_xcorr_chk ] = quadriga_lib.scenpar_validate();
names = fieldnames( scenpar );
assertEqual( size(scenpar), [1, 1] );
assertEqual( numel(names), 171 );
assertEqual( names{1}, 'NumClusters' );
assertEqual( names{106}, 'absTOA_lambda' );
assertEqual( names{107}, 'LOS_scatter_radius' );
assertEqual( names{138}, 'xpr_esa' );
assertEqual( names{139}, 'LSP_fc_min' );
assertEqual( names{165}, 'PolVar_sigma' );
assertEqual( names{166}, 'LOS_state_lambda' );
assertEqual( names{167}, 'IO_state_lambda' );
assertEqual( names{168}, 'O2I_d2D_in_max' );
assertEqual( names{169}, 'DS_VS' );
assertEqual( names{170}, 'DS_VS_a' );
assertEqual( names{171}, 'DS_VS_b' );
assertTrue( ~isfield( scenpar, 'SubpathMethod' ) );
assertEqual( scenpar.NumClusters, 6 );
assertEqual( scenpar.DS_mu, -6 );
assertEqual( scenpar.ES_D_mu_min, -Inf );
assertEqual( scenpar.XPR_sigma, 10 );
assertEqual( scenpar.PolVar_sigma, 0 );
assertEqual( lsp_xcorr, eye(8) );
assertTrue( islogical(lsp_xcorr_chk) && isequal(size(lsp_xcorr_chk), [1, 1]) );
assertTrue( lsp_xcorr_chk );

%% Empty inputs give the default set as well
assertEqual( quadriga_lib.scenpar_validate( [] ), scenpar );
assertEqual( quadriga_lib.scenpar_validate( struct() ), scenpar );
assertEqual( quadriga_lib.scenpar_validate( struct([]) ), scenpar );
assertEqual( quadriga_lib.scenpar_validate( [], [] ), scenpar );
assertEqual( quadriga_lib.scenpar_validate( [], {} ), scenpar );

%% A partial struct: given values are kept, the rest is completed, the field order is canonical
in = struct( 'xpr_esa', 0.25, 'SubpathMethod', 'legacy', 'DS_mu', -7.5, 'ds_kf', -0.4, 'NumClusters', 12 );
[ out, X, chk ] = quadriga_lib.scenpar_validate( in );
assertEqual( fieldnames(out), names );
assertEqual( out.xpr_esa, 0.25 );
assertTrue( ~isfield( out, 'SubpathMethod' ) );                             % 'legacy' is accepted and ignored
assertEqual( out.DS_mu, -7.5 );
assertEqual( out.ds_kf, -0.4 );
assertEqual( out.NumClusters, 12 );
assertEqual( out.NumSubPaths, 20 );
ref = eye(8);
ref(1,2) = -0.4; ref(2,1) = -0.4; ref(7,8) = 0.25; ref(8,7) = 0.25;         % DS-KF and ESA-XPR
assertEqual( X, ref );
assertTrue( chk );

% Round trip: a complete struct is returned unchanged
[ out2, X2 ] = quadriga_lib.scenpar_validate( out );
assertEqual( out2, out );
assertEqual( X2, X );

% A struct with only the fields of QuaDRiGa is completed with the 33 fields QuaDRiGa does not have
legacy = rmfield( out, names(139:171) );
assertEqual( numel(fieldnames(legacy)), 138 );
assertEqual( quadriga_lib.scenpar_validate( legacy ), out );

%% Optional input 'flags'
bad = struct( 'r_DS', -1, 'ds_kf', 0.9, 'ds_sf', 0.9, 'sf_kf', -0.9 );
assert_throws( @() quadriga_lib.scenpar_validate( bad ), 'r_DS' );          % thrown by C++
assert_throws( @() quadriga_lib.scenpar_validate( bad, [] ), 'r_DS' );
[ out3, ~, chk3 ] = quadriga_lib.scenpar_validate( bad, 'nocheck' );
assertEqual( out3.r_DS, -1 );
assertEqual( chk3, false );                                                 % not positive definite, no error
msg_sub = 'Value ''bla'' of ''SubpathMethod'' is not supported; only ''legacy'' is accepted.';
assert_throws( @() quadriga_lib.scenpar_validate( struct('SubpathMethod', 'bla') ), msg_sub );
assert_throws( @() quadriga_lib.scenpar_validate( struct('SubpathMethod', 'bla'), 'nocheck' ), msg_sub );

%% Outputs: none, and fewer than the maximum
quadriga_lib.scenpar_validate( in );
out4 = quadriga_lib.scenpar_validate( in );
assertEqual( out4, out );
[ ~, X5 ] = quadriga_lib.scenpar_validate( in );
assertEqual( X5, X );

%% Type handling: any real numeric class is accepted, the output is double
in6 = struct( 'NumClusters', uint32(12), 'DS_mu', single(-7.5), 'GR_enabled', true, 'NumSubPaths', int64(10) );
out6 = quadriga_lib.scenpar_validate( in6, {} );
assertTrue( isa(out6.NumClusters, 'double') && isa(out6.DS_mu, 'double') && isa(out6.GR_enabled, 'double') );
assertEqual( out6.NumClusters, 12 );
assertEqual( out6.DS_mu, -7.5 );
assertEqual( out6.GR_enabled, 1 );
assertEqual( out6.NumSubPaths, 10 );

%% Errors
assert_throws( @() quadriga_lib.scenpar_validate( in, [], 1 ), 'Wrong number of input arguments.' );
assert_throws( @() out4x( in ), 'Wrong number of output arguments.' );
assert_throws( @() quadriga_lib.scenpar_validate( 5 ), 'must be a 1x1 struct' );
assert_throws( @() quadriga_lib.scenpar_validate( 'legacy' ), 'must be a 1x1 struct' );
assert_throws( @() quadriga_lib.scenpar_validate( [in, in] ), 'must be a 1x1 struct' );
assert_throws( @() quadriga_lib.scenpar_validate( struct('DS_mu', [1, 2]) ), 'Input ''scenpar_in'': field ''DS_mu'' must be a real numeric scalar.' );
assert_throws( @() quadriga_lib.scenpar_validate( struct('DS_mu', []) ), 'Input ''scenpar_in'': field ''DS_mu'' must be a real numeric scalar.' );
assert_throws( @() quadriga_lib.scenpar_validate( struct('DS_mu', 'abc') ), 'Input ''scenpar_in'': field ''DS_mu'' must be a real numeric scalar.' );
assert_throws( @() quadriga_lib.scenpar_validate( struct('DS_mu', 1+2j) ), 'Input ''scenpar_in'': field ''DS_mu'' must be a real numeric scalar.' );
assert_throws( @() quadriga_lib.scenpar_validate( struct('DS_mu', {{1}}) ), 'Input ''scenpar_in'': field ''DS_mu'' must be a real numeric scalar.' );
assert_throws( @() quadriga_lib.scenpar_validate( struct('SubpathMethod', 5) ), 'Input ''scenpar_in'': field ''SubpathMethod'' must be a string.' );
assert_throws( @() quadriga_lib.scenpar_validate( struct('DS_mu_typo', 1) ), 'Unknown key ''DS_mu_typo''' );      % C++
assert_throws( @() quadriga_lib.scenpar_validate( struct('DS_mu_typo', 1), 'nocheck' ), 'Unknown key ''DS_mu_typo''' );
assert_throws( @() quadriga_lib.scenpar_validate( struct('GR_epsilon', 10) ), 'Unknown key ''GR_epsilon''' );     % not supported
assert_throws( @() quadriga_lib.scenpar_validate( struct('DS_mu', NaN) ), 'DS_mu' );
assert_throws( @() quadriga_lib.scenpar_validate( struct('NumClusters', 1001) ), 'from 1 to 1000' );
assert_throws( @() quadriga_lib.scenpar_validate( struct('DS_VS', 4) ), ...              % C++ cross-key check
    'Values of ''DS_VS_a'' and ''DS_VS_b'' must not both be 0 if ''DS_VS'' is > 0.' );
vs = quadriga_lib.scenpar_validate( struct('DS_VS', 4, 'DS_VS_a', 30) );
assertEqual( vs.DS_VS, 4 );
vs = quadriga_lib.scenpar_validate( struct('DS_VS', 4), 'nocheck' );
assertEqual( vs.DS_VS, 4 );

% Errors of the shared helpers carry the identifier of the library
assert_identifier( @() quadriga_lib.scenpar_validate( struct('NumClusters', 7 + 1i) ), 'quadriga_lib:CPPerror' );
vi = quadriga_lib.scenpar_validate( struct('NumClusters', int8(7)) );            % all real classes are read
assertEqual( vi.NumClusters, 7 );

end

% Request 4 outputs so that the nlhs > 3 guard fires
function out4x(varargin)
[~, ~, ~, ~] = quadriga_lib.scenpar_validate( varargin{:} ); %#ok<ASGLU>
end

% Assert that fn() raises an error with the identifier 'id'.
function assert_identifier(fn, id)
try
    fn();
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    if ~strcmp(ME.identifier, id)
        error('moxunit:exceptionNotRaised', ['EXPECTED ID: "', id, '", GOT: "', ME.identifier, '"']);
    end
end
end

% Assert that fn() raises an error whose message contains expected (substring).
function assert_throws(fn, expected)
try
    fn();
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expected)) %#ok<STREMP>
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expected, '", GOT: "', ME.message, '"']);
    end
end
end
