% SPDX-License-Identifier: Apache-2.0
% Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
% Part of quadriga-lib — see LICENSE for terms.

function test_sos_randi
% MEX interface test for quadriga_lib.sos_randi.
% Scope: argument and output handling, defaults, error paths.
% Physics validation lives in the Catch2 suite (test_sos_rand.cpp).

%% Setup
dd  = [5, 20, 0];
pos = [0, 0, 0; 3, 0, 0; 0, 4, 1.5; 100, -50, 2];
pos_b = pos(:, [2, 1, 3]) + 1;

%% Basic call
val = quadriga_lib.sos_randi( dd, pos, 6, [], [], 'Comb256', 7 );
assertEqual( size(val), [4, 3] );                                              % [n_pos, n_gen]
assertTrue( isa(val, 'double') );
assertTrue( all(val(:) >= 1) && all(val(:) <= 6) && all(val(:) == round(val(:))) );

%% The result is the documented composition of preset, phases and evaluation
[phase, rot] = quadriga_lib.sos_init( 256, 6, 7 );                     % column g: generator g, for any n_gen
spatial_freq = quadriga_lib.sos_preset( 'Comb256', 20 ) * rot.';                % the table turned by the rotation
ref = quadriga_lib.sos_val( spatial_freq, phase(:, 2), pos, [], [], {'reciprocal', 'uniform'} );
assertElementsAlmostEqual( val(:, 2), ceil( 6 * ref ), 'absolute', 1e-12 );
freq0 = quadriga_lib.sos_preset( 'Comb256', 0.1 ) * rot.';                      % 0 is replaced by 0.1 m
ref0 = quadriga_lib.sos_val( freq0, phase(:, 3), pos, [], [], {'reciprocal', 'uniform'} );
assertElementsAlmostEqual( val(:, 3), ceil( 6 * ref0 ), 'absolute', 1e-12 );

%% Optional inputs: omitted, empty, explicit
val2 = quadriga_lib.sos_randi( dd, pos, 6, [], [], [], 7 );                            % default preset
assertEqual( val2, val );
val3 = quadriga_lib.sos_randi( dd, pos, 6, [], [], 'Exp128', 7 );
assertEqual( size(val3), [4, 3] );
r1 = quadriga_lib.sos_randi( dd, pos, 6 );                                             % seed -1: new realisation
assertEqual( size(r1), [4, 3] );
assertTrue( all(r1(:) >= 1) && all(r1(:) <= 6) );
v1 = quadriga_lib.sos_randi( dd, pos, 1, [], [], [], 7 );                      % imax reaches the library
assertEqual( v1, ones(4, 3) );
vb = quadriga_lib.sos_randi( dd, pos, 1000, [], [], [], 7 );
ub = quadriga_lib.sos_rand( dd, pos, [], [], [], 7 );
assertEqual( vb, ceil( 1000 * ub ) );

% Two devices with the same decorrelation distance: reciprocal, unchanged when the devices swap
val4 = quadriga_lib.sos_randi( dd, pos, 6, pos_b, [], [], 7 );
ref4 = quadriga_lib.sos_val( spatial_freq, phase(:, 2), pos, pos_b, [], {'reciprocal', 'uniform'} );
assertElementsAlmostEqual( val4(:, 2), ceil( 6 * ref4 ), 'absolute', 1e-12 );
assertEqual( quadriga_lib.sos_randi( dd, pos_b, 6, pos, [], [], 7 ), val4 );
val5 = quadriga_lib.sos_randi( dd, pos, 6, pos_b, dd, [], 7 );                       % equal distances given: the same values
assertEqual( val5, val4 );

% Another decorrelation distance for generator 2: not reciprocal, frequency scale dist_decorr / dist_decorr_b
val6 = quadriga_lib.sos_randi( dd, pos, 6, pos_b, [5, 8, 0], [], 7 );
ref6 = quadriga_lib.sos_val( spatial_freq, phase(:, 2), pos, pos_b, 20/8, 'uniform' );
assertElementsAlmostEqual( val6(:, 2), ceil( 6 * ref6 ), 'absolute', 1e-12 );
assertEqual( val6(:, [1, 3]), val4(:, [1, 3]) );

%% Outputs: none
quadriga_lib.sos_randi( dd, pos, 6 );

%% Type handling and orientation
val7 = quadriga_lib.sos_randi( single(dd'), single(pos), uint32(6), [], [], 'Comb256', int32(7) );
assertTrue( isa(val7, 'double') );
assertEqual( size(val7), [4, 3] );
assertTrue( mean(val7(:) == val(:)) >= 11/12 );                                % single-precision positions may move one value across a step

%% Errors
assert_throws( @() quadriga_lib.sos_randi( dd ), 'Wrong number of input arguments.' );
assert_throws( @() quadriga_lib.sos_randi( dd, pos, 6, [], [], 'Comb256', 7, 1 ), 'Wrong number of input arguments.' );
assert_throws( @() out2( dd, pos, 6 ), 'Wrong number of output arguments.' );
assert_throws( @() quadriga_lib.sos_randi( [5, -1], pos, 6 ), 'dist_decorr' );                     % thrown by C++
assert_throws( @() quadriga_lib.sos_randi( dd, pos, 6, [], dd ), 'dist_decorr_b' );                % thrown by C++
assert_throws( @() quadriga_lib.sos_randi( dd, pos, 6, [], [], 'Comb300' ), 'Input ''preset'' is not a known preset.' );  % thrown by C++
assert_throws( @() quadriga_lib.sos_randi( dd, pos, 0 ), 'imax' );                           % thrown by C++

% imax is validated by the wrapper before the conversion to an unsigned type, so that a negative or
% non-finite value does not wrap around
assert_cpp_error( @() quadriga_lib.sos_randi( dd, pos, -3 ), 'Input ''imax'' must be an integer >= 1.' );
assert_cpp_error( @() quadriga_lib.sos_randi( dd, pos, NaN ), 'Input ''imax'' must be an integer >= 1.' );
assert_cpp_error( @() quadriga_lib.sos_randi( dd, pos, Inf ), 'Input ''imax'' must be an integer >= 1.' );
assert_cpp_error( @() quadriga_lib.sos_randi( dd, pos, [] ), 'Input ''imax'' must be an integer >= 1.' );
assert_throws( @() quadriga_lib.sos_randi( dd, pos, 0.5 ), 'imax' );
assert_throws( @() quadriga_lib.sos_randi( dd, pos, 6, [], [], [], NaN ), 'Input ''seed''' );
assert_throws( @() quadriga_lib.sos_randi( dd, pos, 6, [], [], [], -2 ), 'seed' );                 % thrown by C++

%% Non-integer scalars and vectors for a scalar are rejected
assert_cpp_error( @() quadriga_lib.sos_randi( dd, pos, 6.9, [], [], [], 7 ), 'Input ''imax'' must be an integer >= 1.' );
assert_cpp_error( @() quadriga_lib.sos_randi( dd, pos, 6, [], [], [], 7.9 ), ...
    'Input ''seed'' must be -1 or a non-negative integer.' );
assertEqual( quadriga_lib.sos_randi( dd, pos, 6.0, [], [], [], 7.0 ), val );
assert_cpp_error( @() quadriga_lib.sos_randi( dd, pos, [6, 2], [], [], [], 7 ), 'Input ''imax'' must be a scalar.' );

end

% Request 2 outputs so that the output-count guard fires
function out2(varargin)
[~, ~] = quadriga_lib.sos_randi( varargin{:} ); %#ok<ASGLU>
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
