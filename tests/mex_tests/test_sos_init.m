% SPDX-License-Identifier: Apache-2.0
% Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
% Part of quadriga-lib — see LICENSE for terms.

function test_sos_init
% MEX interface test for quadriga_lib.sos_init.
% Scope: argument and output handling, defaults, error paths.
% Physics validation lives in the Catch2 suite (test_sos_init.cpp).

%% Basic call
phase = quadriga_lib.sos_init( 7, 3, 42 );
assertEqual( size(phase), [7, 3] );
assertTrue( isa(phase, 'double') );
assertTrue( all(phase(:) >= -pi) && all(phase(:) < pi) );
assertTrue( max(abs(phase(:))) > 1 );
assertTrue( numel(unique(phase(:))) == 21 );

%% A seed is reproducible, the fill order is column by column
phase2 = quadriga_lib.sos_init( 7, 3, 42 );
assertEqual( phase2, phase );
phase3 = quadriga_lib.sos_init( 7, 5, 42 );
assertEqual( phase3(:, 1:3), phase );
phase4 = quadriga_lib.sos_init( 3, 7, 42 );                             % arguments not swapped
assertEqual( size(phase4), [3, 7] );
assertEqual( phase4(:), phase(:) );
phase5 = quadriga_lib.sos_init( 7, 3, 43 );
assertTrue( max(abs(phase5(:) - phase(:))) > 0.1 );

%% Optional inputs: omitted, empty, explicit
p1 = quadriga_lib.sos_init( 9, 1 );                                     % random seed
assertEqual( size(p1), [9, 1] );
p2 = quadriga_lib.sos_init( 9, 1, [] );
assertEqual( size(p2), [9, 1] );
assertTrue( max(abs(p1 - p2)) > 1e-6 );                                        % seed -1: new values
p3 = quadriga_lib.sos_init( 7, 1, 42 );
assertEqual( p3, phase(:, 1) );
p4 = quadriga_lib.sos_init( 7, 3, -1 );
assertTrue( max(abs(p4(:) - phase(:))) > 1e-6 );

%% Outputs: none
quadriga_lib.sos_init( 7, 3, 42 );

%% Optional output: rotation (own stream, the phases do not depend on it)
[pr, rot] = quadriga_lib.sos_init( 7, 3, 42 );
assertEqual( pr, phase );
assertEqual( size(rot), [3, 3] );
assertElementsAlmostEqual( rot' * rot, eye(3), 'absolute', 1e-12 );
assertTrue( det(rot) > 0 );
[~, rot2] = quadriga_lib.sos_init( 7, 3, 42 );
assertEqual( rot2, rot );
[~, rot3] = quadriga_lib.sos_init( 7, 3, 43 );
assertTrue( max(abs(rot3(:) - rot(:))) > 1e-3 );

%% Type handling
phase6 = quadriga_lib.sos_init( uint32(7), single(3), int32(42) );
assertEqual( phase6, phase );

%% Errors
assert_throws( @() quadriga_lib.sos_init(), 'Wrong number of input arguments.' );
assert_throws( @() quadriga_lib.sos_init( 7 ), 'Wrong number of input arguments.' );   % n_gen is mandatory
assert_throws( @() quadriga_lib.sos_init( 7, 3, 42, 1 ), 'Wrong number of input arguments.' );
assert_throws( @() out3( 7, 3, 42 ), 'Wrong number of output arguments.' );
assert_throws( @() quadriga_lib.sos_init( 0, 3, 42 ), 'n_coeff' );       % thrown by C++
assert_throws( @() quadriga_lib.sos_init( 7, 0, 42 ), 'n_gen' );         % thrown by C++
assert_throws( @() quadriga_lib.sos_init( 7, 3, -2 ), 'seed' );

% Counts and the seed are validated by the wrapper before the conversion to an integer type
msg_seed = 'Input ''seed'' must be -1 or a non-negative integer.';
assert_cpp_error( @() quadriga_lib.sos_init( -1, 1 ), 'Input ''n_coeff'' must be an integer >= 1.' );
assert_cpp_error( @() quadriga_lib.sos_init( NaN, 1 ), 'Input ''n_coeff'' must be an integer >= 1.' );
assert_cpp_error( @() quadriga_lib.sos_init( [], 1 ), 'Input ''n_coeff'' must be an integer >= 1.' );
assert_cpp_error( @() quadriga_lib.sos_init( 7, -1 ), 'Input ''n_gen'' must be an integer >= 1.' );
assert_cpp_error( @() quadriga_lib.sos_init( 7, Inf ), 'Input ''n_gen'' must be an integer >= 1.' );
assert_cpp_error( @() quadriga_lib.sos_init( 7, 3, NaN ), msg_seed );
assert_cpp_error( @() quadriga_lib.sos_init( 7, 3, Inf ), msg_seed );
assert_cpp_error( @() quadriga_lib.sos_init( 7, 3, -Inf ), msg_seed );
assert_cpp_error( @() quadriga_lib.sos_init( 7, 3, -2 ), msg_seed );
assert_cpp_error( @() quadriga_lib.sos_init( 7, 3, int64(-2) ), msg_seed );

%% Non-integer scalars are rejected
assert_cpp_error( @() quadriga_lib.sos_init( 7.9, 3, 42 ), 'Input ''n_coeff'' must be an integer >= 1.' );
assert_cpp_error( @() quadriga_lib.sos_init( 7, 3.9, 42 ), 'Input ''n_gen'' must be an integer >= 1.' );
assert_cpp_error( @() quadriga_lib.sos_init( 7, 3, 42.9 ), msg_seed );
assert_cpp_error( @() quadriga_lib.sos_init( 7, 3, -1.5 ), msg_seed );
assertEqual( quadriga_lib.sos_init( 7.0, 3.0, 42.0 ), phase );

%% Seeds: -1 (random) and 0 ... 2^63-1; uint64 seeds keep their value, larger seeds are rejected
assertEqual( quadriga_lib.sos_init( 7, 3, uint64(42) ), phase );
assertEqual( quadriga_lib.sos_init( 7, 3, int64(42) ), phase );
s62 = uint64(2)^62;
p62 = quadriga_lib.sos_init( 4, 1, s62 );
assertEqual( quadriga_lib.sos_init( 4, 1, s62 ), p62 );                 % reproducible
assertEqual( quadriga_lib.sos_init( 4, 1, int64(s62) ), p62 );
assertEqual( quadriga_lib.sos_init( 4, 1, 2^62 ), p62 );                % exact as double
assertTrue( max(abs(quadriga_lib.sos_init( 4, 1, s62 + 1 ) - p62)) > 1e-6 );
s_max = uint64(intmax('int64'));
assertEqual( quadriga_lib.sos_init( 4, 1, s_max ), quadriga_lib.sos_init( 4, 1, intmax('int64') ) );
assert_cpp_error( @() quadriga_lib.sos_init( 4, 1, intmax('uint64') ), msg_seed );
assert_cpp_error( @() quadriga_lib.sos_init( 4, 1, s_max + 1 ), msg_seed );
assert_cpp_error( @() quadriga_lib.sos_init( 4, 1, 2^63 ), msg_seed );
p5 = quadriga_lib.sos_init( 7, 3, int64(-1) );                         % -1: random seed
p6 = quadriga_lib.sos_init( 7, 3, int64(-1) );
assertTrue( max(abs(p5(:) - p6(:))) > 1e-6 );

end

% Request 3 outputs so that the output-count guard fires
function out3(varargin)
[~, ~, ~] = quadriga_lib.sos_init( varargin{:} ); %#ok<ASGLU>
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

% Assert that fn() raises quadriga_lib:CPPerror with a message that contains expected (substring).
function assert_cpp_error(fn, expected)
try
    fn();
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    if ~strcmp(ME.identifier, 'quadriga_lib:CPPerror') || isempty(strfind(ME.message, expected)) %#ok<STREMP>
        error('moxunit:exceptionNotRaised', ['EXPECTED: quadriga_lib:CPPerror "', expected, '", GOT: ', ...
            ME.identifier, ' "', ME.message, '"']);
    end
end
end
